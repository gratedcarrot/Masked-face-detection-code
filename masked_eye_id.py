import cv2
import numpy as np
import mediapipe as mp
import time
from scipy.spatial.distance import cosine, euclidean, mahalanobis
from numpy.linalg import norm
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from skimage.feature import local_binary_pattern
from sklearn.preprocessing import normalize

base_model = MobileNetV2(input_shape=(224, 224, 3), weights='imagenet', include_top=False, pooling='avg')
cnn_model = Model(inputs=base_model.input, outputs=base_model.output)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)
drawing_utils = mp.solutions.drawing_utils
drawing_styles = mp.solutions.drawing_styles

def debug_draw_landmarks(image, window_name="Debug"):
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        print(f"❌ No face landmarks detected in {window_name}.")
        return
    annotated = image.copy()
    for face_landmarks in results.multi_face_landmarks:
        drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style()
        )
    cv2.imshow(window_name, annotated)
    cv2.waitKey(1000)
    cv2.destroyWindow(window_name)

def get_angle_deg(p1, p2):
    delta_y = p2[1] - p1[1]
    delta_x = p2[0] - p1[0]
    return np.degrees(np.arctan2(delta_y, delta_x))

def extract_eye_region_with_advanced_geometry(image):
    print("🔍 Detecting landmarks...")
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        print("❌ No face landmarks found.")
        return None, None, None

    h, w = image.shape[:2]
    landmarks = results.multi_face_landmarks[0].landmark
    def point(idx): return np.array([landmarks[idx].x * w, landmarks[idx].y * h])

    left_eye = [33, 133, 159, 145, 468]
    right_eye = [362, 263, 386, 374, 473]

    lw = norm(point(left_eye[0]) - point(left_eye[1]))
    lh = norm(point(left_eye[2]) - point(left_eye[3]))
    rw = norm(point(right_eye[0]) - point(right_eye[1]))
    rh = norm(point(right_eye[2]) - point(right_eye[3]))

    lir_ic = norm(point(468) - point(left_eye[0]))
    lir_oc = norm(point(468) - point(left_eye[1]))
    rir_ic = norm(point(473) - point(right_eye[0]))
    rir_oc = norm(point(473) - point(right_eye[1]))

    iris_ratio_left = lir_ic / lir_oc if lir_oc else 0
    iris_ratio_right = rir_ic / rir_oc if rir_oc else 0
    avg_iris_ratio = (iris_ratio_left + iris_ratio_right) / 2

    hw_ratio_avg = ((lh / lw if lw else 0) + (rh / rw if rw else 0)) / 2
    cross_left = norm(point(left_eye[0]) - point(left_eye[2])) / norm(point(left_eye[1]) - point(left_eye[3])) if norm(point(left_eye[1]) - point(left_eye[3])) else 0
    cross_right = norm(point(right_eye[0]) - point(right_eye[2])) / norm(point(right_eye[1]) - point(right_eye[3])) if norm(point(right_eye[1]) - point(right_eye[3])) else 0
    avg_cross_ratio = (cross_left + cross_right) / 2

    angle_left = get_angle_deg(point(left_eye[0]), point(left_eye[1]))
    angle_right = get_angle_deg(point(right_eye[0]), point(right_eye[1]))
    slant_angle_diff = abs(angle_left - angle_right)

    inner_dist = norm(point(left_eye[0]) - point(right_eye[0]))
    outer_dist = norm(point(left_eye[1]) - point(right_eye[1]))
    center_ratio = inner_dist / outer_dist if outer_dist else 0

    min_x = int(min(point(left_eye[0])[0], point(right_eye[1])[0]) - 10)
    max_x = int(max(point(left_eye[1])[0], point(right_eye[0])[0]) + 10)
    min_y = int(min(point(left_eye[2])[1], point(right_eye[3])[1]) - 20)
    max_y = int(max(point(left_eye[3])[1], point(right_eye[2])[1]) + 20)
    if min_x < 0 or min_y < 0 or max_x > w or max_y > h:
        print("❌ Eye crop out of bounds.")
        return None, None, None

    eye_crop = image[min_y:max_y, min_x:max_x]

    eye_y_alignment = abs(point(left_eye[0])[1] - point(right_eye[0])[1])
    left_brow = np.array([landmarks[105].x * w, landmarks[105].y * h])
    right_brow = np.array([landmarks[334].x * w, landmarks[334].y * h])
    left_eye_center = (point(left_eye[0]) + point(left_eye[1])) / 2
    right_eye_center = (point(right_eye[0]) + point(right_eye[1])) / 2
    left_brow_gap = abs(left_brow[1] - left_eye_center[1])
    right_brow_gap = abs(right_brow[1] - right_eye_center[1])
    avg_brow_gap = (left_brow_gap + right_brow_gap) / 2
    inter_brow_dist = norm(left_brow - right_brow)
    inter_brow_ratio = inter_brow_dist / inner_dist if inner_dist else 0

    raw_geom = np.array([
        outer_dist, center_ratio,
        hw_ratio_avg, avg_cross_ratio,
        avg_iris_ratio, slant_angle_diff,
        eye_y_alignment, avg_brow_gap, inter_brow_ratio
    ])

    scale_sensitive = np.array([outer_dist, eye_y_alignment, avg_brow_gap])
    normalized = scale_sensitive / inner_dist if inner_dist else scale_sensitive

    raw_geom_normalized = np.concatenate((normalized, raw_geom[2:]))
    norm_geom = raw_geom_normalized / norm(raw_geom_normalized) if norm(raw_geom_normalized) else raw_geom_normalized

    return eye_crop, norm_geom, np.append(raw_geom, inner_dist)

def get_cnn_embedding(eye_crop):
    eye_resized = cv2.resize(eye_crop, (224, 224))
    x = preprocess_input(np.expand_dims(eye_resized.astype(np.float32), axis=0))
    embedding = cnn_model.predict(x, verbose=0)
    return embedding.flatten()

def compare_iris_texture(crop1, crop2):
   
    def preprocess_lbp(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64))
        radius = 1
        n_points = 8 * radius
        lbp = local_binary_pattern(resized, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-6)
        return hist

    feat1 = preprocess_lbp(crop1)
    feat2 = preprocess_lbp(crop2)
    similarity = 1 - cosine(feat1, feat2)
    return similarity * 100

def calculate_match_probability(cnn_similarity, geom_similarity, mahal_dist, iris_similarity):
    coef_cnn = 0.5550
    coef_geom = 0.3167
    coef_md = -2.3971
    coef_iris = -0.6086
    intercept = -0.0033
    linear_sum = (
        coef_cnn * cnn_similarity*100 +
        coef_geom * geom_similarity*100 +
        coef_md * mahal_dist +
        coef_iris * iris_similarity*100 +
        intercept
    )
    probability = 1 / (1 + np.exp(-linear_sum))
    final_result = "Match" if probability >= 0.5 else "No Match"
    return final_result, probability


def match_eye_regions(img1, img2, alpha=0.5, debug=False):
    crop1, geom1, raw1 = extract_eye_region_with_advanced_geometry(img1)
    crop2, geom2, raw2 = extract_eye_region_with_advanced_geometry(img2)
    if crop1 is None or crop2 is None:
        return "Face or eyes not detected", 0.0

    if debug:
        cv2.imshow("Eye 1", crop1)
        cv2.imshow("Eye 2", crop2)
        cv2.waitKey(1000)
        cv2.destroyAllWindows()

    emb1 = get_cnn_embedding(crop1)
    emb2 = get_cnn_embedding(crop2)

    emb1_norm = emb1 / norm(emb1) if norm(emb1) else emb1
    emb2_norm = emb2 / norm(emb2) if norm(emb2) else emb2

    geom1_centered = geom1 - np.mean(geom1)
    geom2_centered = geom2 - np.mean(geom2)
    geom_sim = 1 - cosine(geom1_centered, geom2_centered)

    cnn_sim = 1 - cosine(emb1_norm, emb2_norm)
    euclid_dist = euclidean(raw1, raw2)

    mahal_model_path = "mahalanobis_model_full_500.npz"
    try:
        model = np.load(mahal_model_path)
        mean_vec = model["mean"]
        inv_cov = model["inv_cov"]
        std_vec = model["std"]

        inner1 = raw1[-1]
        inner2 = raw2[-1]
        raw1_normed = raw1[:-1] / inner1 if inner1 != 0 else raw1[:-1]
        raw2_normed = raw2[:-1] / inner2 if inner2 != 0 else raw2[:-1]

        centered1 = (raw1_normed - mean_vec) / std_vec
        centered2 = (raw2_normed - mean_vec) / std_vec

        mahal_dist = mahalanobis(centered1, centered2, inv_cov)
    except Exception as e:
        print(f"⚠️ Mahalanobis model error: {e}")
        mahal_dist = -1

    iris_sim = compare_iris_texture(crop1, crop2) / 100
    final_result, probability = calculate_match_probability(cnn_sim, geom_sim, mahal_dist, iris_sim)
    print(f"CNN Similarity: {cnn_sim*100:.2f}%")
    print(f"Geometric Similarity: {geom_sim*100:.2f}%")
    print(f"Mahalanobis Distance: {mahal_dist:.2f}")
    print(f"Iris Texture Similarity: {iris_sim*100:.2f}%")
    print(f"Logistic Model Probability: {probability:.4f}")
    print(f"Final Result: {final_result}")
    return final_result, probability
    


if __name__ == "__main__":
    path1 = "give path of image1.jpg"
    path2 = "give path of image2.jpg"
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)

    print(f"Image 1: {'Loaded (' + path1 + ')' if img1 is not None else 'Not loaded'}")
    print(f"Image 2: {'Loaded (' + path2 + ')' if img2 is not None else 'Not loaded'}")

    # Face Landmarking
    t0 = time.perf_counter()
    debug_draw_landmarks(img1, "Image 1 - Reference")
    debug_draw_landmarks(img2, "Image 2 - Test")
    t1 = time.perf_counter()
    print(f"⏱️ Landmark detection took {t1 - t0:.3f} seconds")

    # Full pipeline
    t2 = time.perf_counter()
    result, _ = match_eye_regions(img1, img2, alpha=0.5, debug=True)
    t3 = time.perf_counter()
    print(f"⏱️ Matching and classification took {t3 - t2:.3f} seconds")

    print(f"🔁 Total runtime: {t3 - t0:.3f} seconds")
