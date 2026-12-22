"""
Penghitung punggung buku TANPA data training.
 
Metode:
  edge       : computer vision klasik (deteksi tepi vertikal + profil kolom).
               Ringan, cepat, tanpa download model. Cocok untuk rak lurus,
               buku berdiri tegak, kamera menghadap frontal.
  yolo       : model YOLO yang sudah dilatih (bobot sendiri, misalnya best.pt,
               atau model COCO bawaan yang punya kelas "book"). Pakai --weights.
  yoloworld-sam : YOLO-World + SAM: kotak kasar diubah jadi mask yang mengikuti bentuk
               dan kemiringan buku, lalu disaring berdasarkan mask (tanpa training).
  seg        : model segmentasi (-seg) atau kotak-miring (-obb) hasil training sendiri.
  yoloworld  : YOLO-World (open-vocabulary / zero-shot). Mendeteksi "book spine"
               lewat teks prompt, tanpa training. Lebih tahan variasi, tapi
               lebih berat. Bobot model terunduh otomatis saat pertama dijalankan.
 
Instalasi:
  pip install opencv-python numpy scipy ultralytics
 
Contoh:
  python book_counter.py --source 0 --method edge            # kamera live
  python book_counter.py --source rak.jpg --method edge      # satu foto
  python book_counter.py --source 0 --method yoloworld       # kamera live, zero-shot
  python book_counter.py --source 0 --method yolo --weights best.pt   # model hasil training sendiri
  python book_counter.py --source rak.jpg --method yolo --weights yolo11s.pt --coco-book
 
Tombol:  q = keluar,  r = pilih ulang area rak (ROI) untuk metode edge
"""
import argparse
import collections
 
import cv2
import numpy as np
from scipy.signal import find_peaks
 
 
# ---------------------------------------------------------------- metode EDGE
def detect_edges(roi, min_width, prominence):
    """Cari garis batas antar buku (tepi vertikal) pada satu baris rak."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
 
    # Sobel arah-x -> menonjolkan tepi vertikal
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gx = cv2.normalize(gx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(gx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
 
    # Pertahankan hanya garis yang cukup panjang secara vertikal (buang teks/noise)
    h = roi.shape[0]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 4, 3)))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
 
    # Profil kolom: seberapa banyak piksel tepi pada tiap posisi x
    profile = bw.sum(axis=0).astype(np.float32) / 255.0
    k = max(min_width // 2, 3)
    profile = np.convolve(profile, np.ones(k) / k, mode="same")
    profile /= profile.max() + 1e-6
 
    peaks, _ = find_peaks(profile, distance=min_width, prominence=prominence)
    return peaks, bw
 
 
def count_edge(frame, roi_box, args):
    x, y, w, h = roi_box
    roi = frame[y:y + h, x:x + w]
    peaks, _ = detect_edges(roi, args.min_width, args.prominence)
 
    # N buku punya N+1 garis batas bila ROI pas dari tepi pertama ke tepi terakhir
    count = max(len(peaks) - 1, 0)
 
    vis = frame.copy()
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 200, 0), 2)
    for p in peaks:
        cv2.line(vis, (x + int(p), y), (x + int(p), y + h), (0, 255, 0), 2)
    return count, vis
 
 
# ---------------------------------------------------------- metode YOLO-WORLD
def load_yoloworld(prompt):
    from ultralytics import YOLOWorld
    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes([prompt])
    return model
 
 
def filter_spines(xyxy, conf, args):
    """Saring kotak khusus rak buku. Mengembalikan indeks kotak yang dipertahankan.
 
    1) buang kotak yang tidak tinggi-ramping (punggung buku berdiri: tinggi >> lebar)
    2) buang kotak "gabungan" yang jauh lebih lebar dari lebar tipikal
    3) NMS horizontal: buku yang berdampingan tidak saling tumpang tindih di sumbu-x,
       jadi dari kotak yang menumpuk di x, hanya yang keyakinannya tertinggi dipertahankan
    """
    if len(xyxy) == 0 or args.no_filter:
        return list(range(len(xyxy)))
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    idx = [i for i in range(len(xyxy)) if h[i] / max(w[i], 1e-6) >= args.min_aspect]
    if not idx:
        return []
    med_w = float(np.median(w[idx]))
    idx = [i for i in idx if w[i] <= args.max_width_ratio * med_w]
    idx.sort(key=lambda i: -conf[i])
    kept = []
    for i in idx:
        ok = True
        for j in kept:
            inter = min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0])
            if inter > args.x_overlap * min(w[i], w[j]):
                ok = False
                break
        if ok:
            kept.append(i)
    return kept
 
 
def run_and_draw(frame, model, args, classes=None):
    res = model.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                        classes=classes, verbose=False)[0]
    xyxy = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
    conf = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros(0)
    kept = filter_spines(xyxy, conf, args)
 
    vis = frame.copy()
    t = max(2, frame.shape[1] // 600)
    for n, i in enumerate(sorted(kept, key=lambda i: xyxy[i, 0]), 1):
        x1, y1, x2, y2 = map(int, xyxy[i])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), t)
        cv2.putText(vis, str(n), (x1 + 4, y1 + 12 * t), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * t, (0, 255, 255), t)
    return len(kept), vis
 
 
def count_yoloworld(frame, model, args):
    return run_and_draw(frame, model, args)
 
 
# ----------------------------------------------------- metode YOLO (terlatih)
def load_yolo(weights):
    from ultralytics import YOLO
    return YOLO(weights)
 
 
def count_yolo(frame, model, args):
    classes = [73] if args.coco_book else None  # 73 = "book" pada dataset COCO
    return run_and_draw(frame, model, args, classes)
 
 
# ------------------------------------- metode SEGMENTASI (mask / kotak miring)
def polys_to_masks(polys, shape, down=4):
    """Rasterkan poligon ke kanvas yang lebih kecil agar hitung IoU cepat."""
    h, w = shape[:2]
    masks = []
    for p in polys:
        m = np.zeros((h // down, w // down), np.uint8)
        if len(p) >= 3:
            cv2.fillPoly(m, [(np.asarray(p) / down).astype(np.int32)], 1)
        masks.append(m.astype(bool))
    return masks
 
 
def filter_polys(polys, confs, shape, args):
    """Saring mask/poligon. Berbeda dari filter kotak, ini tidak bergantung pada
    sumbu-x sehingga cocok untuk buku yang miring."""
    if len(polys) == 0 or args.no_filter:
        return list(range(len(polys)))
    masks = polys_to_masks(polys, shape)
    areas = np.array([m.sum() for m in masks], float)
 
    idx = []
    for i in range(len(polys)):
        if areas[i] <= 0:
            continue
        rect = cv2.minAreaRect(np.asarray(polys[i], np.float32))
        (_, _), (rw, rh), _ = rect
        if max(rw, rh) / max(min(rw, rh), 1e-6) < args.min_aspect:  # harus ramping
            continue
        box = cv2.boxPoints(rect)
        e1, e2 = box[1] - box[0], box[2] - box[1]
        edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        tilt = np.degrees(np.arctan2(abs(edge[0]), abs(edge[1])))  # 0 = tegak lurus
        if tilt <= args.max_tilt:  # sisi panjang harus mendekati vertikal
            idx.append(i)
    if not idx:
        return []
    med = float(np.median(areas[idx]))
    idx = [i for i in idx if areas[i] <= args.max_area_ratio * med]  # buang mask gabungan
    idx.sort(key=lambda i: -confs[i])
 
    kept = []
    for i in idx:
        dup = False
        for j in kept:
            inter = np.logical_and(masks[i], masks[j]).sum()
            if inter / max(min(areas[i], areas[j]), 1) > args.mask_overlap:
                dup = True
                break
        if not dup:
            kept.append(i)
    return kept
 
 
def draw_polys(frame, polys, kept):
    vis, overlay = frame.copy(), frame.copy()
    t = max(2, frame.shape[1] // 600)
    rng = np.random.RandomState(1)
    order = sorted(kept, key=lambda i: np.asarray(polys[i])[:, 0].mean())
    labels = []
    for n, i in enumerate(order, 1):
        pts = np.asarray(polys[i]).astype(np.int32)
        color = tuple(int(c) for c in rng.randint(60, 255, 3))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(vis, [pts], True, color, t)
        labels.append((n, pts.mean(axis=0).astype(int)))
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    for n, (cx, cy) in labels:
        cv2.putText(vis, str(n), (int(cx) - 5 * t, int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 * t, (255, 255, 255), t + 2)
        cv2.putText(vis, str(n), (int(cx) - 5 * t, int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 * t, (0, 0, 0), t)
    return vis
 
 
def load_sam(weights):
    from ultralytics import SAM
    return SAM(weights)
 
 
def count_yoloworld_sam(frame, models, args):
    """YOLO-World memberi kotak kasar -> SAM mengubahnya jadi mask yang pas bentuk buku."""
    yw, sam = models
    res = yw.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)[0]
    if len(res.boxes) == 0:
        return 0, frame.copy()
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    sres = sam(frame, bboxes=boxes.tolist(), verbose=False)[0]
    if sres.masks is None:
        return 0, frame.copy()
    polys = [np.asarray(p, np.float32) for p in sres.masks.xy]
    if len(polys) != len(confs):  # jaga-jaga bila ada mask kosong yang dibuang
        confs = np.ones(len(polys))
    kept = filter_polys(polys, confs, frame.shape, args)
    return len(kept), draw_polys(frame, polys, kept)
 
 
def count_seg(frame, model, args):
    """Untuk model seg (.pt hasil training -seg) atau obb (kotak miring) milikmu."""
    res = model.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)[0]
    if getattr(res, "obb", None) is not None and len(res.obb):
        polys = [p for p in res.obb.xyxyxyxy.cpu().numpy()]
        confs = res.obb.conf.cpu().numpy()
    elif res.masks is not None and len(res.masks):
        polys = [np.asarray(p, np.float32) for p in res.masks.xy]
        confs = res.boxes.conf.cpu().numpy()
    else:
        return 0, frame.copy()
    kept = filter_polys(polys, confs, frame.shape, args)
    return len(kept), draw_polys(frame, polys, kept)
 
 
# ------------------------------------------------------------------- utilitas
def fit_to_screen(img, max_w, max_h):
    """Kecilkan gambar agar muat di layar. Mengembalikan (gambar_kecil, skala)."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale
 
 
def pick_roi(frame, max_w, max_h):
    print("Tarik kotak di sekitar SATU baris rak (dari tepi buku pertama ke terakhir), "
          "lalu tekan ENTER.")
    small, scale = fit_to_screen(frame, max_w, max_h)
    x, y, w, h = cv2.selectROI("Pilih area rak", small, showCrosshair=False)
    cv2.destroyWindow("Pilih area rak")
    if w == 0 or h == 0:
        return None
    # kembalikan koordinat ke resolusi asli
    return (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
 
 
def overlay_count(img, text):
    cv2.putText(img, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6)
    cv2.putText(img, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 2)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="indeks kamera (0,1,..) atau path gambar")
    ap.add_argument("--method", choices=["edge", "yolo", "yoloworld", "yoloworld-sam", "seg"], default="edge")
    # parameter edge
    ap.add_argument("--min-width", type=int, default=12,
                    help="perkiraan lebar punggung buku TERSEMPIT dalam piksel")
    ap.add_argument("--prominence", type=float, default=0.12,
                    help="naikkan jika hitungan berlebih, turunkan jika kurang")
    # parameter yolo terlatih
    ap.add_argument("--weights", default="best.pt",
                    help="path bobot YOLO (.pt) untuk --method yolo")
    ap.add_argument("--coco-book", action="store_true",
                    help="hanya hitung kelas 'book' (id 73) pada model COCO bawaan")
    # parameter yoloworld
    ap.add_argument("--prompt", default="book")
    ap.add_argument("--conf", type=float, default=0.08)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=1280)
    # penyaringan khusus rak buku (yolo & yoloworld)
    ap.add_argument("--min-aspect", type=float, default=1.5,
                    help="tinggi/lebar minimum kotak (punggung buku berdiri biasanya > 1.5)")
    ap.add_argument("--x-overlap", type=float, default=0.5,
                    help="batas tumpang tindih horizontal antar kotak (0-1); turunkan jika masih ganda")
    ap.add_argument("--max-width-ratio", type=float, default=1.8,
                    help="buang kotak yang lebih lebar dari N x lebar tipikal (kotak gabungan)")
    # metode segmentasi (yoloworld-sam & seg)
    ap.add_argument("--sam-weights", default="mobile_sam.pt",
                    help="bobot SAM: mobile_sam.pt (ringan) atau sam_b.pt (lebih akurat, besar)")
    ap.add_argument("--mask-overlap", type=float, default=0.5,
                    help="batas tumpang tindih mask (0-1); turunkan jika masih ada mask ganda")
    ap.add_argument("--max-tilt", type=float, default=45,
                    help="kemiringan maksimum punggung buku dari garis tegak (derajat); "
                         "naikkan jika ada buku yang tidur/miring ekstrem")
    ap.add_argument("--max-area-ratio", type=float, default=2.5,
                    help="buang mask yang luasnya > N x luas tipikal (mask gabungan)")
    ap.add_argument("--no-filter", action="store_true",
                    help="matikan penyaringan, tampilkan semua deteksi mentah")
    ap.add_argument("--display-width", type=int, default=1280,
                    help="lebar maksimum jendela tampilan (piksel)")
    ap.add_argument("--display-height", type=int, default=720,
                    help="tinggi maksimum jendela tampilan (piksel)")
    ap.add_argument("--smooth", type=int, default=15,
                    help="jumlah frame untuk median penghalus hitungan")
    args = ap.parse_args()
 
    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source)) if is_cam else None
    static = None if is_cam else cv2.imread(args.source)
    if not is_cam and static is None:
        raise SystemExit(f"Gagal membaca gambar: {args.source}")
 
    model = None
    if args.method == "yoloworld":
        model = load_yoloworld(args.prompt)
    elif args.method == "yolo":
        model = load_yolo(args.weights)
    elif args.method == "seg":
        model = load_yolo(args.weights)
    elif args.method == "yoloworld-sam":
        model = (load_yoloworld(args.prompt), load_sam(args.sam_weights))
    roi_box = None
    history = collections.deque(maxlen=args.smooth)
 
    while True:
        if is_cam:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = static.copy()
 
        if args.method == "edge":
            if roi_box is None:
                roi_box = pick_roi(frame, args.display_width, args.display_height) or (0, 0, frame.shape[1], frame.shape[0])
            count, vis = count_edge(frame, roi_box, args)
        elif args.method == "yolo":
            count, vis = count_yolo(frame, model, args)
        elif args.method == "seg":
            count, vis = count_seg(frame, model, args)
        elif args.method == "yoloworld-sam":
            count, vis = count_yoloworld_sam(frame, model, args)
        else:
            count, vis = count_yoloworld(frame, model, args)
 
        history.append(count)
        stable = int(np.median(history))
        vis, _ = fit_to_screen(vis, args.display_width, args.display_height)
        overlay_count(vis, f"Buku: {stable}  (frame ini: {count})")
        cv2.imshow("Book Counter", vis)
 
        key = cv2.waitKey(1 if is_cam else 0) & 0xFF
        if key == ord("q") or (not is_cam and key != ord("r")):
            break
        if key == ord("r"):
            roi_box = None
 
    if cap:
        cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    main()
 