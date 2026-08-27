import traceback
import logging

logger = logging.getLogger(__name__)

import os
import numpy as np
import soundfile as sf
import torch
from io import BytesIO

from infer.audio import load_audio, wav2
from infer.module.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)
from infer.vc.pipeline import Pipeline
from infer.vc.utils import *
from i18n.i18n import I18nAuto
from tools.progress import batch_status, should_report
from tools.cuda_graph import clear_cuda_graph_cache

try:
    import librosa
    import librosa.util

    _HAS_LIBROSA = True
except Exception:
    _HAS_LIBROSA = False
    librosa = None


i18n = I18nAuto()

# chunked inference defaults
CHUNK_SR = 16000
DEFAULT_CHUNK_SECONDS = 11.0
DEFAULT_OVERLAP_SECONDS = 0.3
DEFAULT_SILENCE_THRESHOLD_DB = -40.0
DEFAULT_SEARCH_SECONDS = 1.5
DEFAULT_HOP_MS = 20
DEFAULT_MIN_SILENCE_MS = 300


def _db_to_linear(db):
    return 10.0 ** (float(db) / 20.0)


def _rms_frames(audio, hop, win):
    if _HAS_LIBROSA:
        try:
            # center=False keeps mapping simple: frame 0 starts at sample 0
            rms = librosa.feature.rms(y=audio, frame_length=win, hop_length=hop, center=False)[0]
            return rms
        except Exception:
            pass
    # fallback numpy
    if len(audio) < win:
        return np.array([np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12)], dtype=np.float32)
    # frame
    n_frames = 1 + (len(audio) - win) // hop
    if n_frames <= 0:
        return np.array([np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12)], dtype=np.float32)
    frames = librosa.util.frame(audio, frame_length=win, hop_length=hop) if _HAS_LIBROSA and hasattr(librosa.util, "frame") else np.lib.stride_tricks.sliding_window_view(audio, win)[::hop].T if len(audio) >= win else audio
    try:
        if isinstance(frames, np.ndarray) and frames.ndim == 2:
            rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=0) + 1e-12)
        else:
            rms = np.array([np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12)], dtype=np.float32)
    except Exception:
        rms = np.array([np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12)], dtype=np.float32)
    return rms.astype(np.float32)


def _is_silent_chunk(chunk, threshold_linear, hop, win):
    if chunk is None or len(chunk) == 0:
        return True
    # pure silence: max rms below threshold
    try:
        rms = _rms_frames(chunk, hop, win)
        if rms.size == 0:
            return float(np.max(np.abs(chunk))) < threshold_linear
        return float(np.max(rms)) < threshold_linear
    except Exception:
        return float(np.max(np.abs(chunk))) < threshold_linear


def _find_silence_cut_in_window(window, sr, search_len, hop, win, threshold_linear):
    if len(window) <= 0:
        return len(window), True
    # For inference we want to keep timing, so search whole window for latest silence, not only last 1.5s.
    # Pick latest silence frame that is at least 55% into window to avoid too small chunks.
    try:
        rms = _rms_frames(window, hop, win)
    except Exception:
        return len(window), True
    if rms.size == 0:
        return len(window), True
    # Find all silence frames below threshold
    silence_mask = rms < threshold_linear
    if not np.any(silence_mask):
        return len(window), True
    # Consider only frames where sample position >= 0.55*len and <= len - win (to keep some trailing)
    min_pos = int(len(window) * 0.55)
    # Map frame index to sample center
    # sample_pos = idx*hop + win//2
    # So idx >= (min_pos - win//2)/hop
    min_idx = max(0, int((min_pos - win // 2 + hop - 1) // hop))
    # Also avoid cutting within last win (keep at least win samples at end)
    max_idx = max(0, min(len(rms) - 1, int((len(window) - win) // hop)))
    if min_idx > max_idx:
        return len(window), True
    # Among silence frames in [min_idx, max_idx], pick latest, and among nearby, pick most silent if multiple
    # Take latest silence frame
    candidate_indices = np.where(silence_mask[min_idx : max_idx + 1])[0]
    if candidate_indices.size == 0:
        return len(window), True
    # candidate_indices relative to min_idx, convert to absolute
    candidate_indices = candidate_indices + min_idx
    # Prefer latest silence for max chunk size
    # If there is a long silence, latest frame will be near end of silence (just before voice). That's good for split.
    # To avoid picking edge of silence where rms just dips, we can within last candidates pick minimal rms
    # For now pick latest
    latest_idx = int(candidate_indices[-1])
    # Optionally refine: within a small window around latest (e.g., 0.3s) pick minimal rms for cleanest cut
    refine_window = int(0.3 * sr // hop) + 1  # 0.3s in frames
    refine_start = max(min_idx, latest_idx - refine_window)
    refine_end = min(max_idx, latest_idx + 1)
    refine_slice = rms[refine_start:refine_end]
    if refine_slice.size > 0:
        # pick minimal rms within refine window near latest silence
        local_min = int(np.argmin(refine_slice)) + refine_start
        # choose more silent if it is still silence
        if rms[local_min] < threshold_linear:
            latest_idx = local_min
    sample_pos = latest_idx * hop + win // 2
    sample_pos = int(np.clip(sample_pos, min_pos, len(window) - win))
    # Ensure cut at least win away from end to keep some audio after silence
    if sample_pos >= len(window) - win // 2:
        sample_pos = len(window) - win
    cut = sample_pos
    if cut < len(window) * 0.55 or cut >= len(window):
        return len(window), True
    return int(cut), False


def silence_aware_slice(
    audio,
    sr=CHUNK_SR,
    max_sec=DEFAULT_CHUNK_SECONDS,
    overlap_sec=DEFAULT_OVERLAP_SECONDS,
    threshold_db=DEFAULT_SILENCE_THRESHOLD_DB,
    search_sec=DEFAULT_SEARCH_SECONDS,
    hop_ms=DEFAULT_HOP_MS,
    min_silence_ms=DEFAULT_MIN_SILENCE_MS,
):
    if audio is None or len(audio) == 0:
        return [audio], []
    # force mono for slicing; pipeline handles mono already (load_audio mono)
    if isinstance(audio, np.ndarray) and audio.ndim > 1:
        audio = np.mean(audio, axis=0)
    audio = np.asarray(audio, dtype=np.float32)
    max_len = int(float(max_sec) * sr)
    overlap = int(float(overlap_sec) * sr)
    search_len = int(float(search_sec) * sr)
    hop = int(float(hop_ms) * sr / 1000.0)
    hop = max(1, hop)
    win = int(float(min_silence_ms) * sr / 1000.0)
    # win as in Slicer: 4*hop but capped by min_silence
    win = min(4 * hop, max(hop, win))
    win = max(1, win)
    threshold_linear = _db_to_linear(threshold_db)

    if max_len <= 0 or len(audio) <= max_len:
        return [audio], []

    # Full-coverage sliding window: no Slicer (which drops silence). Keep 100% of samples.
    chunks = []
    hard_flags = []
    pos = 0
    n = len(audio)
    # ensure overlap < max_len
    overlap = int(min(overlap, max_len - 1)) if max_len > 1 else 0
    while pos < n:
        remaining = n - pos
        if remaining <= max_len:
            chunks.append(audio[pos:])
            break
        window = audio[pos : pos + max_len]
        cut, is_hard = _find_silence_cut_in_window(window, sr, search_len, hop, win, threshold_linear)
        if cut <= hop:
            cut = max_len
            is_hard = True
        end = pos + cut
        if end > n:
            end = n
            is_hard = False
        # avoid zero-length
        if end <= pos:
            end = pos + max_len
            is_hard = True
            if end > n:
                end = n
        chunks.append(audio[pos:end])
        if end >= n:
            break
        hard_flags.append(bool(is_hard))
        if is_hard and overlap > 0:
            pos = end - overlap
            # ensure forward progress: at least 1 sample advance
            if pos <= (end - max_len):
                pos = end - overlap
            if pos <= (chunks[-1].size and 0):  # dummy to keep linter happy
                pass
            if pos < 0:
                pos = 0
            if pos >= end:
                pos = end - overlap
                if pos < 0:
                    pos = 0
            # ensure not stuck
            if pos == (end - cut) and cut == max_len:
                # hard cut at max, pos correctly set
                pass
            if pos <= (pos - 1) and pos >= end:
                pos = end - 1
        else:
            pos = end
        if pos < 0:
            pos = 0
        if pos >= n:
            break
        if len(chunks) > 4000:
            logger.warning("Too many chunks (%s), abort splitting", len(chunks))
            break
    if len(hard_flags) > max(0, len(chunks) - 1):
        hard_flags = hard_flags[: len(chunks) - 1]
    while len(hard_flags) < max(0, len(chunks) - 1):
        hard_flags.append(False)
    return chunks, hard_flags


def _crossfade_concat(chunks, hard_flags, overlap_sec, sr):
    if not chunks:
        return np.array([], dtype=np.int16)
    if len(chunks) == 1:
        arr = chunks[0]
        return np.asarray(arr, dtype=np.int16) if arr.dtype != np.int16 else arr
    overlap = int(float(overlap_sec) * sr)
    overlap = max(0, overlap)
    # convert to float for mixing
    float_chunks = []
    for c in chunks:
        arr = np.asarray(c)
        if arr.dtype == np.int16:
            float_chunks.append(arr.astype(np.float32))
        else:
            # pipeline returns int16; if float, keep
            float_chunks.append(arr.astype(np.float32))
    result = float_chunks[0]
    for i in range(1, len(chunks)):
        cur = float_chunks[i]
        is_hard = bool(hard_flags[i - 1]) if i - 1 < len(hard_flags) else False
        if is_hard and overlap > 0:
            actual = min(overlap, len(result), len(cur))
            if actual > 0:
                fade_out = np.linspace(1.0, 0.0, actual, dtype=np.float32)
                fade_in = 1.0 - fade_out
                mixed = result[-actual:].astype(np.float32) * fade_out + cur[:actual].astype(np.float32) * fade_in
                result = np.concatenate([result[:-actual], mixed, cur[actual:]])
            else:
                result = np.concatenate([result, cur])
        else:
            result = np.concatenate([result, cur])
    result = np.clip(result, -32768, 32767).astype(np.int16)
    return result


def inference_status(title, state, detail=""):
    lines = ["【%s】" % i18n(title), "%s：%s" % (i18n("状态"), i18n(state))]
    if detail:
        lines.extend(["", str(detail).strip()])
    return "\n".join(lines)


class VC:
    def __init__(self, config):
        self.n_spk = None
        self.tgt_sr = None
        self.net_g = None
        self.pipeline = None
        self.cpt = None
        self.version = None
        self.if_f0 = None
        self.version = None
        self.hubert_model = None

        self.config = config

    def get_vc(self, sid, *to_return_protect):
        logger.info("%s: %s", i18n("选择模型"), sid)

        to_return_protect0 = {
            "visible": self.if_f0 != 0,
            "value": (
                to_return_protect[0] if self.if_f0 != 0 and to_return_protect else 0.5
            ),
            "__type__": "update",
        }
        to_return_protect1 = {
            "visible": self.if_f0 != 0,
            "value": (
                to_return_protect[1] if self.if_f0 != 0 and to_return_protect else 0.33
            ),
            "__type__": "update",
        }

        if sid == "" or sid == []:
            if (
                self.hubert_model is not None
            ):  # 考虑到轮询, 需要加个判断看是否 sid 是由有模型切换到无模型的
                logger.info(i18n("清理模型缓存"))
                clear_cuda_graph_cache(self.net_g)
                clear_cuda_graph_cache(self.hubert_model)
                del (self.net_g, self.n_spk, self.hubert_model, self.tgt_sr)  # ,cpt
                self.hubert_model = self.net_g = self.n_spk = self.hubert_model = (
                    self.tgt_sr
                ) = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                ###楼下不这么折腾清理不干净
                self.if_f0 = self.cpt.get("f0", 1)
                self.version = self.cpt.get("version", "v1")
                if self.version == "v1":
                    if self.if_f0 == 1:
                        self.net_g = SynthesizerTrnMs256NSFsid(
                            *self.cpt["config"], is_half=self.config.is_half
                        )
                    else:
                        self.net_g = SynthesizerTrnMs256NSFsid_nono(*self.cpt["config"])
                elif self.version == "v2":
                    if self.if_f0 == 1:
                        self.net_g = SynthesizerTrnMs768NSFsid(
                            *self.cpt["config"], is_half=self.config.is_half
                        )
                    else:
                        self.net_g = SynthesizerTrnMs768NSFsid_nono(*self.cpt["config"])
                del self.net_g, self.cpt
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return (
                {"visible": False, "__type__": "update"},
                {
                    "visible": True,
                    "value": to_return_protect0,
                    "__type__": "update",
                },
                {
                    "visible": True,
                    "value": to_return_protect1,
                    "__type__": "update",
                },
                "",
                "",
            )
        person = f'{os.getenv("weight_root")}/{sid}'
        logger.info("%s: %s", i18n("正在加载模型"), person)

        if self.net_g is not None:
            clear_cuda_graph_cache(self.net_g)

        self.cpt = torch.load(person, map_location="cpu")
        self.tgt_sr = self.cpt["config"][-1]
        self.cpt["config"][-3] = self.cpt["weight"]["emb_g.weight"].shape[0]  # n_spk
        self.if_f0 = self.cpt.get("f0", 1)
        self.version = self.cpt.get("version", "v1")

        synthesizer_class = {
            ("v1", 1): SynthesizerTrnMs256NSFsid,
            ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
            ("v2", 1): SynthesizerTrnMs768NSFsid,
            ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
        }

        self.net_g = synthesizer_class.get(
            (self.version, self.if_f0), SynthesizerTrnMs256NSFsid
        )(*self.cpt["config"], is_half=self.config.is_half)

        del self.net_g.enc_q

        self.net_g.load_state_dict(self.cpt["weight"], strict=False)
        self.net_g.eval().to(self.config.device)
        if self.config.is_half:
            self.net_g = self.net_g.half()
        else:
            self.net_g = self.net_g.float()

        self.pipeline = Pipeline(self.tgt_sr, self.config)
        n_spk = self.cpt["config"][-3]
        index = {"value": get_index_path_from_model(sid), "__type__": "update"}
        logger.info("%s: %s", i18n("选择索引"), index["value"])

        return (
            (
                {"visible": True, "maximum": n_spk, "__type__": "update"},
                to_return_protect0,
                to_return_protect1,
                index,
                index,
            )
            if to_return_protect
            else {"visible": True, "maximum": n_spk, "__type__": "update"}
        )

    def vc_single(
        self,
        sid,
        input_audio_path,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        resample_sr,
        rms_mix_rate,
        protect,
    ):
        if input_audio_path is None:
            return inference_status("单次推理", "等待输入", i18n("请上传音频文件")), None
        f0_up_key = int(f0_up_key)
        try:
            audio = load_audio(input_audio_path, 16000)
            audio_max = np.abs(audio).max() / 0.95
            if audio_max > 1:
                audio /= audio_max
            times = [0, 0, 0]

            if self.hubert_model is None:
                self.hubert_model = load_hubert(self.config)

            if file_index:
                file_index = (
                    file_index.strip(" ")
                    .strip('"')
                    .strip("\n")
                    .strip('"')
                    .strip(" ")
                    .replace("trained", "added")
                )
            else:
                file_index = ""  # 防止小白写错，自动帮他替换掉

            audio_opt = self.pipeline.pipeline(
                self.hubert_model,
                self.net_g,
                sid,
                audio,
                times,
                f0_up_key,
                f0_method,
                file_index,
                index_rate,
                self.if_f0,
                self.tgt_sr,
                resample_sr,
                rms_mix_rate,
                self.version,
                protect,
            )
            if self.tgt_sr != resample_sr >= 16000:
                tgt_sr = resample_sr
            else:
                tgt_sr = self.tgt_sr
            index_info = (
                "%s：%s" % (i18n("索引"), file_index)
                if os.path.exists(file_index)
                else "%s：%s" % (i18n("索引"), i18n("未使用"))
            )
            return (
                inference_status(
                    "单次推理",
                    "成功",
                    "%s\n%s：%s %.2fs | F0 %.2fs | %s %.2fs"
                    % (
                        index_info,
                        i18n("耗时"),
                        i18n("特征"),
                        times[0],
                        times[1],
                        i18n("合成"),
                        times[2],
                    ),
                ),
                (tgt_sr, audio_opt),
            )
        except Exception:
            info = traceback.format_exc()
            logger.warning(info)
            return inference_status("单次推理", "失败", info), (None, None)

    def vc_multi(
        self,
        sid,
        dir_path,
        opt_root,
        paths,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        resample_sr,
        rms_mix_rate,
        protect,
        format1,
    ):
        try:
            dir_path = (
                (dir_path or "")
                .strip(" ")
                .strip('"')
                .strip("\n")
                .strip('"')
                .strip(" ")
            )  # 防止小白拷路径头尾带了空格和"和回车
            opt_root = (
                (opt_root or "")
                .strip(" ")
                .strip('"')
                .strip("\n")
                .strip('"')
                .strip(" ")
            )
            if not opt_root:
                yield inference_status(
                    "批量推理", "等待输入", i18n("请填写输出文件夹路径")
                )
                return
            os.makedirs(opt_root, exist_ok=True)
            try:
                if dir_path != "":
                    paths = [
                        os.path.join(dir_path, name) for name in os.listdir(dir_path)
                    ]
                else:
                    paths = [path if isinstance(path, str) else path.name for path in (paths or [])]
            except Exception:
                traceback.print_exc()
                paths = [
                    path if isinstance(path, str) else path.name for path in (paths or [])
                ]
            total = len(paths)
            if total == 0:
                yield batch_status(i18n("批量推理"), 0, 0, 0, 0)
                return
            success = 0
            failed = 0
            failures = []
            for idx, path in enumerate(paths):
                item_failed = False
                info, opt = self.vc_single(
                    sid,
                    path,
                    f0_up_key,
                    f0_method,
                    file_index,
                    index_rate,
                    resample_sr,
                    rms_mix_rate,
                    protect,
                )
                if opt and opt[0] is not None and opt[1] is not None:
                    try:
                        tgt_sr, audio_opt = opt
                        if format1 in ["wav", "flac"]:
                            sf.write(
                                "%s/%s.%s"
                                % (
                                    opt_root,
                                    os.path.splitext(os.path.basename(path))[0],
                                    format1,
                                ),
                                audio_opt,
                                tgt_sr,
                            )
                        else:
                            path = "%s/%s.%s" % (
                                opt_root,
                                os.path.splitext(os.path.basename(path))[0],
                                format1,
                            )
                            with BytesIO() as wavf:
                                sf.write(wavf, audio_opt, tgt_sr, format="wav")
                                wavf.seek(0, 0)
                                with open(path, "wb") as outf:
                                    wav2(wavf, outf, format1)
                        success += 1
                    except Exception:
                        info = "%s\n%s" % (info, traceback.format_exc())
                        failed += 1
                        item_failed = True
                        failures.append("%s：%s" % (os.path.basename(path), info))
                else:
                    failed += 1
                    item_failed = True
                    failures.append("%s：%s" % (os.path.basename(path), info))
                if should_report(idx, total) or item_failed:
                    yield batch_status(
                        i18n("批量推理"),
                        idx + 1,
                        total,
                        success,
                        failed,
                        os.path.basename(path),
                        failures,
                    )
        except Exception:
            yield inference_status("批量推理", "失败", traceback.format_exc())

    def vc_single_chunked(
        self,
        sid,
        input_audio_path,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        resample_sr,
        rms_mix_rate,
        protect,
        enable_chunk=False,
        chunk_seconds=11.0,
        overlap_seconds=0.3,
        silence_threshold_db=-40.0,
    ):
        if not enable_chunk:
            return self.vc_single(
                sid,
                input_audio_path,
                f0_up_key,
                f0_method,
                file_index,
                index_rate,
                resample_sr,
                rms_mix_rate,
                protect,
            )
        if input_audio_path is None:
            return inference_status("单次推理", "等待输入", i18n("请上传音频文件")), None
        f0_up_key = int(f0_up_key)
        try:
            audio = load_audio(input_audio_path, 16000)
            if audio is None or len(audio) == 0:
                return inference_status("单次推理", "失败", i18n("无法读取音频：%s") % input_audio_path), (None, None)
            audio_max = np.abs(audio).max() / 0.95
            if audio_max > 1:
                audio /= audio_max
            # slice
            chunks, hard_flags = silence_aware_slice(
                audio,
                sr=CHUNK_SR,
                max_sec=float(chunk_seconds),
                overlap_sec=float(overlap_seconds),
                threshold_db=float(silence_threshold_db),
            )
            logger.info(
                "Chunked single: %s -> %s chunks (max %.1fs, overlap %.2fs, thresh %.1fdB)",
                os.path.basename(str(input_audio_path)),
                len(chunks),
                float(chunk_seconds),
                float(overlap_seconds),
                float(silence_threshold_db),
            )
            if len(chunks) == 1:
                # single chunk: check pure silence bypass first
                if self.tgt_sr != resample_sr >= 16000:
                    _tgt = resample_sr
                else:
                    _tgt = self.tgt_sr or 40000
                _hop = int(float(DEFAULT_HOP_MS) * CHUNK_SR / 1000.0)
                _hop = max(1, _hop)
                _win = int(float(DEFAULT_MIN_SILENCE_MS) * CHUNK_SR / 1000.0)
                _win = min(4 * _hop, max(_hop, _win))
                _thr = _db_to_linear(float(silence_threshold_db))
                if _is_silent_chunk(audio, _thr, _hop, _win):
                    tgt_sr = _tgt
                    out_len = int(round(len(audio) * float(tgt_sr) / float(CHUNK_SR)))
                    audio_opt = np.zeros(out_len, dtype=np.int16)
                    times = [0, 0, 0]
                    index_info = "%s：%s" % (i18n("索引"), file_index if file_index and os.path.exists(file_index) else i18n("未使用"))
                    detail = "%s\n%s：%s %.2fs | F0 %.2fs | %s %.2fs | %s：%s 切片 | %s：1" % (
                        index_info, i18n("耗时"), i18n("特征"), times[0], times[1], i18n("合成"), times[2], i18n("切片"), len(chunks), i18n("静音直通"),
                    )
                    return inference_status("单次推理", "成功", detail), (tgt_sr, audio_opt)
                times = [0, 0, 0]
                if self.hubert_model is None:
                    self.hubert_model = load_hubert(self.config)
                if file_index:
                    file_index = file_index.strip(" ").strip('"').strip("\n").strip('"').strip(" ").replace("trained", "added")
                else:
                    file_index = ""
                audio_opt = self.pipeline.pipeline(
                    self.hubert_model,
                    self.net_g,
                    sid,
                    audio,
                    times,
                    f0_up_key,
                    f0_method,
                    file_index,
                    index_rate,
                    self.if_f0,
                    self.tgt_sr,
                    resample_sr,
                    rms_mix_rate,
                    self.version,
                    protect,
                )
                if self.tgt_sr != resample_sr >= 16000:
                    tgt_sr = resample_sr
                else:
                    tgt_sr = self.tgt_sr
                index_info = "%s：%s" % (i18n("索引"), file_index) if os.path.exists(file_index) else "%s：%s" % (i18n("索引"), i18n("未使用"))
                detail = "%s\n%s：%s %.2fs | F0 %.2fs | %s %.2fs | %s：%s 切片" % (
                    index_info,
                    i18n("耗时"),
                    i18n("特征"),
                    times[0],
                    times[1],
                    i18n("合成"),
                    times[2],
                    i18n("切片"),
                    len(chunks),
                )
                return inference_status("单次推理", "成功", detail), (tgt_sr, audio_opt)

            if self.hubert_model is None:
                self.hubert_model = load_hubert(self.config)
            if file_index:
                file_index = file_index.strip(" ").strip('"').strip("\n").strip('"').strip(" ").replace("trained", "added")
            else:
                file_index = ""
            if self.tgt_sr != resample_sr >= 16000:
                tgt_sr = resample_sr
            else:
                tgt_sr = self.tgt_sr
            # need tgt_sr for silence passthrough before loop
            if tgt_sr is None:
                tgt_sr = 40000
            # silence detection params for passthrough (reuse slicing params)
            _passthrough_hop = int(float(DEFAULT_HOP_MS) * CHUNK_SR / 1000.0)
            _passthrough_hop = max(1, _passthrough_hop)
            _passthrough_win = int(float(DEFAULT_MIN_SILENCE_MS) * CHUNK_SR / 1000.0)
            _passthrough_win = min(4 * _passthrough_hop, max(_passthrough_hop, _passthrough_win))
            _passthrough_thr = _db_to_linear(float(silence_threshold_db))
            times_acc = [0.0, 0.0, 0.0]
            outputs = []
            hard_count = sum(1 for h in hard_flags if h)
            silence_count = len(hard_flags) - hard_count
            bypassed = 0
            for ci, chunk in enumerate(chunks):
                # pure silence -> keep original timing but generate silence at tgt_sr (bypass model to avoid artifacts & preserve timing)
                if _is_silent_chunk(chunk, _passthrough_thr, _passthrough_hop, _passthrough_win):
                    out_len = int(round(len(chunk) * float(tgt_sr) / float(CHUNK_SR)))
                    audio_opt = np.zeros(out_len, dtype=np.int16)
                    times = [0, 0, 0]
                    bypassed += 1
                else:
                    times = [0, 0, 0]
                    audio_opt = self.pipeline.pipeline(
                        self.hubert_model,
                        self.net_g,
                        sid,
                        chunk,
                        times,
                        f0_up_key,
                        f0_method,
                        file_index,
                        index_rate,
                        self.if_f0,
                        self.tgt_sr,
                        resample_sr,
                        rms_mix_rate,
                        self.version,
                        protect,
                    )
                outputs.append(audio_opt)
                times_acc[0] += times[0]
                times_acc[1] += times[1]
                times_acc[2] += times[2]
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
            overlap_eff = float(overlap_seconds) if hard_count > 0 else 0.0
            final_audio = _crossfade_concat(outputs, hard_flags, overlap_eff, tgt_sr)
            if bypassed:
                logger.info("Silence passthrough: %s/%s chunks bypassed", bypassed, len(chunks))
            index_info = "%s：%s" % (i18n("索引"), file_index) if os.path.exists(file_index) else "%s：%s" % (i18n("索引"), i18n("未使用"))
            base_detail = "%s\n%s：%s %.2fs | F0 %.2fs | %s %.2fs | %s：%s (静音切 %s, 硬切 %s, 重叠 %.2fs)" % (
                index_info,
                i18n("耗时"),
                i18n("特征"),
                times_acc[0],
                times_acc[1],
                i18n("合成"),
                times_acc[2],
                i18n("切片"),
                len(chunks),
                silence_count,
                hard_count,
                overlap_eff,
            )
            if bypassed:
                detail = base_detail + " | %s：%s" % (i18n("静音直通"), bypassed)
            else:
                detail = base_detail
            logger.info("Chunked single done: chunks=%s hard=%s silence=%s bypass=%s final_len=%s sr=%s", len(chunks), hard_count, silence_count, bypassed, len(final_audio), tgt_sr)
            return inference_status("单次推理", "成功", detail), (tgt_sr, final_audio)
        except Exception:
            info = traceback.format_exc()
            logger.warning(info)
            return inference_status("单次推理", "失败", info), (None, None)

    def vc_multi_chunked(
        self,
        sid,
        dir_path,
        opt_root,
        paths,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        resample_sr,
        rms_mix_rate,
        protect,
        format1,
        enable_chunk=False,
        chunk_seconds=11.0,
        overlap_seconds=0.3,
        silence_threshold_db=-40.0,
    ):
        if not enable_chunk:
            yield from self.vc_multi(
                sid, dir_path, opt_root, paths, f0_up_key, f0_method, file_index, index_rate, resample_sr, rms_mix_rate, protect, format1
            )
            return
        try:
            dir_path = (dir_path or "").strip(" ").strip('"').strip("\n").strip('"').strip(" ")
            opt_root = (opt_root or "").strip(" ").strip('"').strip("\n").strip('"').strip(" ")
            if not opt_root:
                yield inference_status("批量推理", "等待输入", i18n("请填写输出文件夹路径"))
                return
            os.makedirs(opt_root, exist_ok=True)
            try:
                if dir_path != "":
                    paths = [os.path.join(dir_path, name) for name in os.listdir(dir_path)]
                else:
                    paths = [path if isinstance(path, str) else path.name for path in (paths or [])]
            except Exception:
                traceback.print_exc()
                paths = [path if isinstance(path, str) else path.name for path in (paths or [])]
            total = len(paths)
            if total == 0:
                yield batch_status(i18n("批量推理"), 0, 0, 0, 0)
                return
            success = 0
            failed = 0
            failures = []
            for idx, path in enumerate(paths):
                item_failed = False
                info, opt = self.vc_single_chunked(
                    sid,
                    path,
                    f0_up_key,
                    f0_method,
                    file_index,
                    index_rate,
                    resample_sr,
                    rms_mix_rate,
                    protect,
                    enable_chunk,
                    chunk_seconds,
                    overlap_seconds,
                    silence_threshold_db,
                )
                base = os.path.basename(str(path))
                # append chunk details to info is already included
                if opt and opt[0] is not None and opt[1] is not None:
                    try:
                        tgt_sr, audio_opt = opt
                        out_name = os.path.splitext(base)[0]
                        if format1 in ["wav", "flac"]:
                            sf.write("%s/%s.%s" % (opt_root, out_name, format1), audio_opt, tgt_sr)
                        else:
                            out_path = "%s/%s.%s" % (opt_root, out_name, format1)
                            with BytesIO() as wavf:
                                sf.write(wavf, audio_opt, tgt_sr, format="wav")
                                wavf.seek(0, 0)
                                with open(out_path, "wb") as outf:
                                    wav2(wavf, outf, format1)
                        success += 1
                    except Exception:
                        info = "%s\n%s" % (info, traceback.format_exc())
                        failed += 1
                        item_failed = True
                        failures.append("%s：%s" % (base, info))
                else:
                    failed += 1
                    item_failed = True
                    failures.append("%s：%s" % (base, info))
                if should_report(idx, total) or item_failed:
                    yield batch_status(i18n("批量推理"), idx + 1, total, success, failed, base, failures)
        except Exception:
            yield inference_status("批量推理", "失败", traceback.format_exc())
