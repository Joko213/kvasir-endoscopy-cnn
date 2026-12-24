import base64
import io
import weakref
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

# Urutan kelas harus sama persis dengan saat training
CLASS_NAMES = ["esophagitis", "normal-cecum", "ulcerative-colitis"]
INPUT_SIZE = 224
LAST_CONV_LAYER_NAME = "top_conv"

# WAJIB diselaraskan dengan hasil Fase 1:
#   "pad"     -> jika dataset_resized_224 menggunakan Metode B (letterbox padding)
#   "stretch" -> jika dataset_resized_224 menggunakan tf.image.resize tanpa padding
RESIZE_MODE = "pad"

# Batas validasi gambar produksi
MIN_IMAGE_SIZE = 32
MIN_GRAY_STD = 5.0

# Cache internal per instance model (mencegah rebuild Model tiap request & bebas memory leak)
_MODEL_BUNDLE_CACHE: "weakref.WeakKeyDictionary[tf.keras.Model, _ModelBundle]" = weakref.WeakKeyDictionary()


@dataclass
class _ModelBundle:
    embed_model: tf.keras.Model
    grad_model: tf.keras.Model
    last_conv_layer_name: str
    dense_w_tf: Optional[tf.Tensor]
    dense_b_tf: Optional[tf.Tensor]
    dense_w_np: Optional[np.ndarray]
    dense_b_np: Optional[np.ndarray]


@dataclass
class OODArtifact:
    """Menyimpan parameter detektor OOD post-hoc yang dimuat dari file .npz."""
    train_embs_norm: Optional[np.ndarray] = None
    knn_k: int = 10
    knn_threshold: Optional[float] = None
    class_means: Optional[np.ndarray] = None
    inv_cov: Optional[np.ndarray] = None
    mahal_normalize: bool = True
    mahal_threshold: Optional[float] = None
    temperature: float = 1.0
    energy_threshold: Optional[float] = None
    confidence_threshold: Optional[float] = None
    entropy_threshold: Optional[float] = None


def _opt_float(data: np.lib.npyio.NpzFile, key: str) -> Optional[float]:
    if key not in data.files:
        return None
    val = float(np.asarray(data[key]).reshape(-1)[0])
    return val if np.isfinite(val) else None


def load_ood_artifact(npz_path: str) -> OODArtifact:
    """
    Memuat artefak OOD post-hoc (hasil Fase 3) satu kali saat startup FastAPI.
    Embedding float16 di-cast ke float32 saat load agar matmul CPU lebih cepat.
    """
    with np.load(npz_path, allow_pickle=False) as data:
        train_embs_norm = None
        if "train_embs_norm" in data.files:
            train_embs_norm = np.asarray(data["train_embs_norm"], dtype=np.float32)

        class_means = (
            np.asarray(data["class_means"], dtype=np.float32)
            if "class_means" in data.files
            else None
        )
        inv_cov = (
            np.asarray(data["inv_cov"], dtype=np.float32)
            if "inv_cov" in data.files
            else None
        )
        mahal_normalize = (
            bool(int(np.asarray(data["mahal_normalize"]).reshape(-1)[0]))
            if "mahal_normalize" in data.files
            else True
        )
        knn_k = (
            int(np.asarray(data["knn_k"]).reshape(-1)[0])
            if "knn_k" in data.files
            else 10
        )
        temp_val = _opt_float(data, "temperature")

        return OODArtifact(
            train_embs_norm=train_embs_norm,
            knn_k=knn_k,
            knn_threshold=_opt_float(data, "knn_threshold"),
            class_means=class_means,
            inv_cov=inv_cov,
            mahal_normalize=mahal_normalize,
            mahal_threshold=_opt_float(data, "mahal_threshold"),
            temperature=temp_val if (temp_val is not None and temp_val > 0) else 1.0,
            energy_threshold=_opt_float(data, "energy_threshold"),
            confidence_threshold=_opt_float(data, "confidence_threshold"),
            entropy_threshold=_opt_float(data, "entropy_threshold"),
        )


def init_model_bundle(
    model: tf.keras.Model,
    last_conv_layer_name: str = LAST_CONV_LAYER_NAME,
) -> _ModelBundle:
    """
    Membangun dan menyimpan cache sub-model (embedding + Grad-CAM + bobot Dense)
    sekali per instance model. Panggil eksplisit saat startup FastAPI untuk warm-up.
    """
    cached = _MODEL_BUNDLE_CACHE.get(model)
    if cached is not None and cached.last_conv_layer_name == last_conv_layer_name:
        return cached

    base_model = model.layers[0]
    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    conv_outputs_tensor = last_conv_layer.output

    x_tensor = base_model.output
    gap_tensor = None
    for layer in model.layers[1:]:
        x_tensor = layer(x_tensor)
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            gap_tensor = x_tensor

    if gap_tensor is None:
        raise ValueError("Layer GlobalAveragePooling2D tidak ditemukan pada model.layers[1:].")

    embed_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[gap_tensor, x_tensor],
    )
    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[conv_outputs_tensor, gap_tensor, x_tensor],
    )

    dense_w_tf = dense_b_tf = dense_w_np = dense_b_np = None
    last_layer = model.layers[-1]
    if isinstance(last_layer, tf.keras.layers.Dense):
        weights = last_layer.get_weights()
        if len(weights) == 2:
            dense_w_np = np.asarray(weights[0], dtype=np.float64)
            dense_b_np = np.asarray(weights[1], dtype=np.float64)
            dense_w_tf = tf.constant(weights[0], dtype=tf.float32)
            dense_b_tf = tf.constant(weights[1], dtype=tf.float32)

    bundle = _ModelBundle(
        embed_model=embed_model,
        grad_model=grad_model,
        last_conv_layer_name=last_conv_layer_name,
        dense_w_tf=dense_w_tf,
        dense_b_tf=dense_b_tf,
        dense_w_np=dense_w_np,
        dense_b_np=dense_b_np,
    )
    _MODEL_BUNDLE_CACHE[model] = bundle
    return bundle


def normalize_pil_image(image: Image.Image) -> Image.Image:
    """
    Memperbaiki orientasi EXIF (foto HP) dan mengonversi gambar ke RGB secara aman
    (menangani alpha channel RGBA/LA/P dengan latar hitam bersih).
    """
    img = ImageOps.exif_transpose(image)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (0, 0, 0))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def validate_input_image(
    img_rgb: Image.Image,
    min_size: int = MIN_IMAGE_SIZE,
    min_gray_std: float = MIN_GRAY_STD,
) -> Tuple[bool, Optional[str]]:
    """Validasi dasar sebelum inferensi: resolusi minimum & deteksi gambar polos/gelap total."""
    w, h = img_rgb.size
    if w < min_size or h < min_size:
        return False, f"Resolusi gambar terlalu kecil ({w}x{h} px; minimum {min_size}x{min_size} px)."

    gray = np.asarray(img_rgb.convert("L"), dtype=np.float32)
    if float(np.std(gray)) < min_gray_std:
        return False, "Gambar tampak polos, gelap total, atau tidak memiliki kontras visual memadai."

    return True, None


def compute_pad_box(
    orig_h: int,
    orig_w: int,
    target_size: int = INPUT_SIZE,
) -> Tuple[int, int, int, int]:
    """Menghitung koordinat letterbox (pad_top, pad_left, new_h, new_w) yang deterministik."""
    scale = min(target_size / orig_w, target_size / orig_h)
    new_h = max(1, min(target_size, int(round(orig_h * scale))))
    new_w = max(1, min(target_size, int(round(orig_w * scale))))
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    return pad_top, pad_left, new_h, new_w


def preprocess_image_with_meta(
    image: Image.Image,
    resize_mode: str = RESIZE_MODE,
    normalize_input: bool = True,
) -> Tuple[tf.Tensor, Optional[Tuple[int, int, int, int]], Image.Image]:
    """
    Mengubah PIL Image menjadi tensor (1, 224, 224, 3) skala [0, 255] float32.
    PENTING: Jangan dibagi 255, karena EfficientNetB0 di dalam model sudah
    memiliki layer Rescaling dan Normalization internal.
    """
    img_rgb = normalize_pil_image(image) if normalize_input else image.convert("RGB")
    arr = np.asarray(img_rgb, dtype=np.float32)  # skala [0, 255]
    orig_h, orig_w = arr.shape[:2]

    if resize_mode == "pad":
        pad_top, pad_left, new_h, new_w = compute_pad_box(orig_h, orig_w, INPUT_SIZE)
        resized = tf.image.resize(arr, (new_h, new_w), method="bilinear", antialias=True)
        padded = tf.image.pad_to_bounding_box(resized, pad_top, pad_left, INPUT_SIZE, INPUT_SIZE)
        pad_info: Optional[Tuple[int, int, int, int]] = (pad_top, pad_left, new_h, new_w)
        return tf.expand_dims(padded, axis=0), pad_info, img_rgb

    if resize_mode == "stretch":
        resized = tf.image.resize(arr, (INPUT_SIZE, INPUT_SIZE), method="bilinear", antialias=True)
        return tf.expand_dims(resized, axis=0), None, img_rgb

    raise ValueError(f"resize_mode tidak dikenal: {resize_mode!r}. Gunakan 'pad' atau 'stretch'.")


def preprocess_image(image: Image.Image) -> tf.Tensor:
    """Wrapper backward-compatible yang hanya mengembalikan tensor (1, 224, 224, 3)."""
    img_tensor, _, _ = preprocess_image_with_meta(image, resize_mode=RESIZE_MODE)
    return img_tensor


def compute_entropy(probs: np.ndarray) -> float:
    """Menghitung Shannon entropy (nats) dari distribusi probabilitas 3 kelas."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0)
    return float(-np.sum(probs * np.log(probs)))


def compute_temperature_scaled_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax stabil secara numerik dengan Temperature Scaling."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled)
    exp_vals = np.exp(scaled)
    return exp_vals / np.sum(exp_vals)


def compute_energy_score(logits: np.ndarray, temperature: float = 1.0) -> float:
    """Energy score E(x) = -T * logsumexp(z / T). Nilai lebih tinggi (kurang negatif) = lebih OOD."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    max_val = float(np.max(scaled))
    lse = max_val + float(np.log(np.sum(np.exp(scaled - max_val))))
    return float(-temperature * lse)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def compute_knn_cosine_distance(
    embedding: np.ndarray,
    train_embs_norm: np.ndarray,
    k: int = 10,
) -> float:
    """Rata-rata jarak cosine (1 - cos_sim) ke k tetangga terdekat di train set."""
    q_norm = _l2_normalize(embedding)
    sims = train_embs_norm @ q_norm
    k_eff = max(1, min(int(k), sims.shape[0]))
    top_k = np.partition(sims, -k_eff)[-k_eff:]
    return float(1.0 - np.mean(top_k))


def compute_mahalanobis_distance(
    embedding: np.ndarray,
    class_means: np.ndarray,
    inv_cov: np.ndarray,
    l2_normalize: bool = True,
) -> float:
    """Jarak Mahalanobis minimum ke centroid kelas (tied covariance dengan shrinkage)."""
    z = _l2_normalize(embedding) if l2_normalize else np.asarray(embedding, dtype=np.float32)
    diffs = class_means - z[None, :]  # (C, D)
    d2 = np.sum((diffs @ inv_cov) * diffs, axis=1)
    return float(np.sqrt(max(float(np.min(d2)), 0.0)))


def evaluate_reject_option(
    probs: np.ndarray,
    confidence_threshold: float = 0.65,
    entropy_threshold: float = 0.70,
) -> Tuple[bool, float, float]:
    """Fungsi backward-compatible untuk evaluasi reject berbasis softmax saja."""
    max_prob = float(np.max(probs))
    entropy = compute_entropy(probs)
    rejected = (max_prob < confidence_threshold) or (entropy > entropy_threshold)
    return rejected, max_prob, entropy


def evaluate_ood_decision(
    raw_probs: np.ndarray,
    logits: Optional[np.ndarray],
    embedding: np.ndarray,
    confidence_threshold: float,
    entropy_threshold: float,
    ood_artifact: Optional[OODArtifact] = None,
) -> Tuple[bool, Optional[str], np.ndarray, float, float, Dict[str, Optional[float]]]:
    """
    Mengevaluasi keputusan reject menggunakan gabungan sinyal:
    1) Max Prob & Entropy (menggunakan Temperature Scaling jika tersedia)
    2) Energy Score (opsional dari OODArtifact)
    3) k-NN Cosine Distance pada embedding GAP 1280-d (opsional)
    4) Class-conditional Mahalanobis Distance pada embedding GAP 1280-d (opsional)
    """
    temperature = 1.0
    conf_thr = confidence_threshold
    ent_thr = entropy_threshold
    energy_score: Optional[float] = None
    knn_dist: Optional[float] = None
    mahal_dist: Optional[float] = None

    if ood_artifact is not None:
        temperature = ood_artifact.temperature
        if ood_artifact.confidence_threshold is not None:
            conf_thr = ood_artifact.confidence_threshold
        if ood_artifact.entropy_threshold is not None:
            ent_thr = ood_artifact.entropy_threshold

    if logits is not None and ood_artifact is not None:
        cal_probs = compute_temperature_scaled_probs(logits, temperature=temperature)
        energy_score = compute_energy_score(logits, temperature=temperature)
    else:
        cal_probs = np.asarray(raw_probs, dtype=np.float64)

    max_prob = float(np.max(cal_probs))
    entropy = compute_entropy(cal_probs)

    if ood_artifact is not None:
        if ood_artifact.train_embs_norm is not None:
            knn_dist = compute_knn_cosine_distance(
                embedding, ood_artifact.train_embs_norm, k=ood_artifact.knn_k
            )
        if ood_artifact.class_means is not None and ood_artifact.inv_cov is not None:
            mahal_dist = compute_mahalanobis_distance(
                embedding,
                ood_artifact.class_means,
                ood_artifact.inv_cov,
                l2_normalize=ood_artifact.mahal_normalize,
            )

    ood_scores: Dict[str, Optional[float]] = {
        "temperature": float(temperature),
        "energy": energy_score,
        "knn_distance": knn_dist,
        "mahalanobis_distance": mahal_dist,
    }

    # Urutan pengecekan alasan penolakan (paling spesifik untuk Near-OOD di cek juga)
    if (
        ood_artifact is not None
        and ood_artifact.knn_threshold is not None
        and knn_dist is not None
        and knn_dist > ood_artifact.knn_threshold
    ):
        return True, "ood_knn_distance", cal_probs, max_prob, entropy, ood_scores

    if (
        ood_artifact is not None
        and ood_artifact.mahal_threshold is not None
        and mahal_dist is not None
        and mahal_dist > ood_artifact.mahal_threshold
    ):
        return True, "ood_mahalanobis_distance", cal_probs, max_prob, entropy, ood_scores

    if (
        ood_artifact is not None
        and ood_artifact.energy_threshold is not None
        and energy_score is not None
        and energy_score > ood_artifact.energy_threshold
    ):
        return True, "high_energy", cal_probs, max_prob, entropy, ood_scores

    if max_prob < conf_thr:
        return True, "low_confidence", cal_probs, max_prob, entropy, ood_scores

    if entropy > ent_thr:
        return True, "high_entropy", cal_probs, max_prob, entropy, ood_scores

    return False, None, cal_probs, max_prob, entropy, ood_scores


def make_gradcam_bypass(
    img_tensor: tf.Tensor,
    model: tf.keras.Model,
    pred_index: int,
    last_conv_layer_name: str = LAST_CONV_LAYER_NAME,
    use_logits: bool = True,
) -> np.ndarray:
    """
    Grad-CAM kompatibel Keras 3 dengan caching sub-model.
    Secara default memakai logit pra-softmax (gap @ W + b) agar gradien tidak hilang
    saat probabilitas kelas mendekati 1.0.
    """
    bundle = init_model_bundle(model, last_conv_layer_name=last_conv_layer_name)

    with tf.GradientTape() as tape:
        conv_outputs, gap_outputs, predictions = bundle.grad_model(img_tensor, training=False)
        if use_logits and bundle.dense_w_tf is not None and bundle.dense_b_tf is not None:
            logits = tf.matmul(tf.cast(gap_outputs, tf.float32), bundle.dense_w_tf) + bundle.dense_b_tf
            target = logits[:, pred_index]
        else:
            target = predictions[:, pred_index]

    grads = tape.gradient(target, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 1e-12:
        heatmap = heatmap / max_val

    return heatmap.numpy().astype(np.float32)


def overlay_heatmap(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    pad_info: Optional[Tuple[int, int, int, int]] = None,
    resize_mode: str = RESIZE_MODE,
    gradcam_on_padded: bool = False,
) -> Image.Image:
    """
    Menumpuk heatmap Grad-CAM (skala 0..1) secara presisi:
    - Jika resize_mode='pad' dan gradcam_on_padded=False:
      heatmap (7x7) di-upsample ke (224x224) terlebih dahulu, lalu di-unpad
      ke area konten asli sebelum di-resize ke dimensi gambar asli.
    - Tidak melakukan re-normalisasi setelah unpad agar bobot visual tetap jujur.
    """
    base_rgb = np.asarray(original_image.convert("RGB"))
    orig_h, orig_w = base_rgb.shape[:2]

    if gradcam_on_padded and resize_mode == "pad":
        pad_top, pad_left, new_h, new_w = (
            pad_info if pad_info is not None else compute_pad_box(orig_h, orig_w, INPUT_SIZE)
        )
        resized = tf.image.resize(
            base_rgb.astype(np.float32), (new_h, new_w), method="bilinear", antialias=True
        )
        target_rgb = tf.image.pad_to_bounding_box(
            resized, pad_top, pad_left, INPUT_SIZE, INPUT_SIZE
        ).numpy()
        target_rgb = np.uint8(np.clip(target_rgb, 0, 255))
        heatmap_resized = cv2.resize(heatmap, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    else:
        target_rgb = base_rgb
        if pad_info is not None and resize_mode == "pad":
            pad_top, pad_left, new_h, new_w = pad_info
            heatmap_224 = cv2.resize(heatmap, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
            heatmap_crop = heatmap_224[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            heatmap_resized = cv2.resize(heatmap_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        else:
            heatmap_resized = cv2.resize(heatmap, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    heatmap_u8 = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    superimposed = heatmap_rgb * alpha + target_rgb * (1.0 - alpha)
    superimposed = np.uint8(np.clip(superimposed, 0, 255))
    return Image.fromarray(superimposed)


def image_to_base64(image: Image.Image, quality: int = 90) -> str:
    """Mengubah PIL Image menjadi string Base64 JPEG (tanpa prefix data URI)."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def predict_image(
    model: tf.keras.Model,
    image: Image.Image,
    confidence_threshold: float = 0.65,
    entropy_threshold: float = 0.70,
    include_gradcam: bool = True,
    resize_mode: str = RESIZE_MODE,
    ood_artifact: Optional[OODArtifact] = None,
    gradcam_on_padded: bool = False,
    use_logits_gradcam: bool = True,
) -> Dict:
    """
    Fungsi utama endpoint FastAPI (kontrak 7 key lama tetap dipertahankan,
    ditambah key diagnostik 'rejection_reason' dan 'ood_scores').
    """
    # 1. Normalisasi EXIF/RGB satu kali agar orientasi prediksi & Grad-CAM selalu sama
    img_rgb = normalize_pil_image(image)
    is_valid, invalid_msg = validate_input_image(img_rgb)
    if not is_valid:
        return {
            "status": "rejected",
            "predicted_class": None,
            "confidence": 0.0,
            "entropy": 0.0,
            "probabilities": {name: 0.0 for name in CLASS_NAMES},
            "gradcam_base64": None,
            "message": invalid_msg,
            "rejection_reason": "invalid_image",
            "ood_scores": None,
        }

    # 2. Preprocessing skala [0, 255] + metadata letterbox untuk unpad Grad-CAM
    img_tensor, pad_info, _ = preprocess_image_with_meta(
        img_rgb, resize_mode=resize_mode, normalize_input=False
    )

    # 3. Satu forward pass cepat (embed + probs) memakai model ter-cache
    bundle = init_model_bundle(model)
    gap_tensor, probs_tensor = bundle.embed_model(img_tensor, training=False)
    embedding = gap_tensor.numpy()[0]
    raw_probs = probs_tensor.numpy()[0]

    logits = None
    if bundle.dense_w_np is not None and bundle.dense_b_np is not None:
        logits = embedding.astype(np.float64) @ bundle.dense_w_np + bundle.dense_b_np

    # 4. Evaluasi OOD multi-sinyal
    rejected, reason, cal_probs, max_prob, entropy, ood_scores = evaluate_ood_decision(
        raw_probs=raw_probs,
        logits=logits,
        embedding=embedding,
        confidence_threshold=confidence_threshold,
        entropy_threshold=entropy_threshold,
        ood_artifact=ood_artifact,
    )

    prob_dict = {name: float(p) for name, p in zip(CLASS_NAMES, cal_probs)}

    if rejected:
        reason_text = {
            "ood_knn_distance": "Gambar menyimpang dari sebaran fitur kelas target (OOD k-NN).",
            "ood_mahalanobis_distance": "Gambar menyimpang dari sebaran fitur kelas target (OOD Mahalanobis).",
            "high_energy": "Skor energi menunjukkan ketidakpastian tinggi (OOD).",
            "low_confidence": "Kepercayaan model di bawah ambang batas (OOD).",
            "high_entropy": "Distribusi probabilitas terlalu tersebar (OOD).",
        }.get(reason, "Gambar tidak termasuk dalam 3 kelas yang dikenali (OOD).")
        return {
            "status": "rejected",
            "predicted_class": None,
            "confidence": max_prob,
            "entropy": entropy,
            "probabilities": prob_dict,
            "gradcam_base64": None,
            "message": reason_text,
            "rejection_reason": reason,
            "ood_scores": ood_scores,
        }

    pred_idx = int(np.argmax(cal_probs))
    predicted_class = CLASS_NAMES[pred_idx]

    # 5. Grad-CAM hanya dihitung untuk gambar yang diterima
    gradcam_base64 = None
    if include_gradcam:
        heatmap = make_gradcam_bypass(
            img_tensor, model, pred_idx, use_logits=use_logits_gradcam
        )
        overlay_img = overlay_heatmap(
            img_rgb,
            heatmap,
            pad_info=pad_info,
            resize_mode=resize_mode,
            gradcam_on_padded=gradcam_on_padded,
        )
        gradcam_base64 = image_to_base64(overlay_img)

    return {
        "status": "accepted",
        "predicted_class": predicted_class,
        "confidence": max_prob,
        "entropy": entropy,
        "probabilities": prob_dict,
        "gradcam_base64": gradcam_base64,
        "message": "Prediksi berhasil.",
        "rejection_reason": None,
        "ood_scores": ood_scores,
    }