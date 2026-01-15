import cv2
import time
import os
from collections import deque
import numpy as np
from rknn.api import RKNN
import matplotlib.pyplot as plt
import math 


from control import control, close_serial
from bno055_uart import BNO055Compass, BridgeProcessor


# Ghi video + log (theo style của file pasted)
SAVE_VIDEO = True
VIDEO_DIR = '/home/orangepi/CDS_UTE_2025/log_videos'
VIDEO_FPS = 20.0
LOG_EVERY_N = 50

conf_thres = 0.75
iou_thres = 0.45
input_width = 320
input_height = 320

def xywh2xyxy(x):
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y

def clip_boxes(boxes, shape):
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, shape[1])  # x1, x2
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, shape[0])  # y1, y2


def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    boxes[..., [0, 2]] -= pad[0]  # x padding
    boxes[..., [1, 3]] -= pad[1]  # y padding
    boxes[..., :4] /= gain
    clip_boxes(boxes, img0_shape)
    return boxes

def crop_mask(masks, boxes):
    n, h, w = masks.shape
    x1, y1, x2, y2 = np.split(boxes[:, :, None], 4, axis=1)
    r = np.arange(w, dtype=np.float32)[None, None, :]  # rows shape(1,w,1)
    c = np.arange(h, dtype=np.float32)[None, :, None]  # cols shape(h,1,1)

    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))

def sigmoid(x): 
    return 1.0/(1+np.exp(-x))

def process_mask(protos, masks_in, bboxes, shape):

    c, mh, mw = protos.shape  # CHW
    ih, iw = shape
    masks = sigmoid(masks_in @ protos.reshape(c, -1)).reshape(-1, mh, mw)  # CHW 【lulu】

    downsampled_bboxes = bboxes.copy()
    downsampled_bboxes[:, 0] *= mw / iw
    downsampled_bboxes[:, 2] *= mw / iw
    downsampled_bboxes[:, 3] *= mh / ih
    downsampled_bboxes[:, 1] *= mh / ih

    masks = crop_mask(masks, downsampled_bboxes)  # CHW
    masks = np.transpose(masks, [1,2,0])
    # masks = cv2.resize(masks, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    masks = cv2.resize(masks, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    if masks.ndim == 3:
        masks = np.transpose(masks, [2,0,1])
    return np.where(masks>0.5,masks,0)

def nms(bboxes, scores, threshold=0.5):
    x1 = bboxes[:, 0]
    y1 = bboxes[:, 1]
    x2 = bboxes[:, 2]
    y2 = bboxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1: break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, (xx2 - xx1))
        h = np.maximum(0.0, (yy2 - yy1))
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter)
        ids = np.where(iou <= threshold)[0]
        order = order[ids + 1]

    return keep


def non_max_suppression(
        prediction,
        conf_thres=0.25,
        iou_thres=0.45,
        classes=None,
        agnostic=False,
        multi_label=False,
        labels=(),
        max_det=300,
        nc=0,  # number of classes (optional)
):

    # Checks
    assert 0 <= conf_thres <= 1, f'Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0'
    assert 0 <= iou_thres <= 1, f'Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0'
    
    #【lulu】prediction.shape[1]：box + cls + num_masks
    bs = prediction.shape[0]              # batch size
    nc = nc or (prediction.shape[1] - 4)  # number of classes
    nm = prediction.shape[1] - nc - 4     # num_masks
    mi = 4 + nc                           # mask start index
    xc = np.max(prediction[:, 4:mi], axis=1) > conf_thres ## 【lulu】

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    time_limit = 0.5 + 0.05 * bs  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)
    merge = False  # use merge-NMS

    t = time.time()
    output = [np.zeros((0,6 + nm))] * bs ## 【lulu】

    for xi, x in enumerate(prediction):  # image_3c index, image_3c inference
        # Apply constraints
        # x[((x[:, 2:4] < min_wh) | (x[:, 2:4] > max_wh)).any(1), 4] = 0  # width-height

        x = np.transpose(x,[1,0])[xc[xi]] ## 【lulu】
        # If none remain process next image_3c
        if not x.shape[0]: continue

        # Detections matrix nx6 (xyxy, conf, cls)
        box, cls, mask = np.split(x, [4, 4+nc], axis=1) ## 【lulu】
        box = xywh2xyxy(box)  # center_x, center_y, width, height) to (x1, y1, x2, y2)

        j = np.argmax(cls, axis=1)  ## 【lulu】
        conf = cls[np.array(range(j.shape[0])), j].reshape(-1,1)
        x = np.concatenate([box, conf, j.reshape(-1,1), mask], axis=1)[conf.reshape(-1,)>conf_thres]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n: continue
        x = x[np.argsort(x[:, 4])[::-1][:max_nms]]  # sort by confidence and remove excess boxes 【lulu】
        # Batched NMS
        c = x[:, 5:6] * max_wh  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = nms(boxes, scores, iou_thres) ## 【lulu】
        i = i[:max_det]  # limit detections

        output[xi] = x[i]

        if (time.time() - t) > time_limit:
            # LOGGER.warning(f'WARNING ⚠️ NMS time limit {time_limit:.3f}s exceeded')
            break  # time limit exceeded
        # print(f'WARNING ⚠️ NMS time limit {(time.time() - t):.3f}s exceeded')
    return output

def make_anchors(feats_shape, strides, grid_cell_offset=0.5):
    """Generate anchors from features."""
    anchor_points, stride_tensor = [], []
    assert feats_shape is not None
    dtype_ = np.float
    for i, stride in enumerate(strides):
        _, _, h, w = feats_shape[i]
        sx = np.arange(w, dtype=dtype_) + grid_cell_offset  # shift x
        sy = np.arange(h, dtype=dtype_) + grid_cell_offset  # shift y

        sy, sx = np.meshgrid(sy, sx, indexing='ij') 
        anchor_points.append(np.stack((sx, sy), -1).reshape(-1, 2))
        stride_tensor.append(np.full((h * w, 1), stride, dtype=dtype_))
    return np.concatenate(anchor_points), np.concatenate(stride_tensor)

def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    """Transform distance(ltrb) to box(xywh or xyxy)."""
    lt, rb = np.split(distance, 2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return np.concatenate((c_xy, wh), dim)  # xywh bbox
    return np.concatenate((x1y1, x2y2), dim)  # xyxy bbox

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    # Resize and pad image while meeting stride-multiple constraints
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, ratio, (dw, dh)

def preprocess(image, input_height, input_width):
    image_3c = image

    # Convert the image_3c color space from BGR to RGB
    image_3c = cv2.cvtColor(image_3c, cv2.COLOR_BGR2RGB)

    # Resize the image_3c to match the input shape
    image_3c, ratio, dwdh = letterbox(image_3c, new_shape=[input_height, input_width], auto=False)

    # Normalize the image_3c data by dividing it by 255.0
    image_4c = np.array(image_3c) / 255.0

    # Transpose the image_3c to have the channel dimension as the first dimension
    image_4c = np.transpose(image_4c, (2, 0, 1))  # Channel first

    # Expand the dimensions of the image_3c data to match the expected input shape
    image_4c = np.expand_dims(image_4c, axis=0).astype(np.float32)

    image_4c = np.ascontiguousarray(image_4c)  # contiguous
    
    # Return the preprocessed image_3c data
    return image_4c, image_3c

def postprocess(preds, img, orig_img, OBJ_THRESH, NMS_THRESH, classes=None):
    p = non_max_suppression(preds[0],
                                OBJ_THRESH,
                                NMS_THRESH,
                                agnostic=False,
                                max_det=300,
                                nc=classes,
                                classes=None)        
    #print(p)                    
    results = []
    proto = preds[1]  
    for i, pred in enumerate(p):
        shape = orig_img.shape
        if not len(pred):
            results.append([[], [], []])  # save empty boxes
            continue
        masks = process_mask(proto[i], pred[:, 6:], pred[:, :4], img.shape[2:])  # HWC
        pred[:, :4] = scale_boxes(img.shape[2:], pred[:, :4], shape).round()
        results.append([pred[:, :6], masks, shape[:2]])
    return results

def gen_color(class_num):
    color_list = []
    np.random.seed(1)
    while 1:
        a = list(map(int, np.random.choice(range(255),3)))
        if(np.sum(a)==0): continue
        color_list.append(a)
        if len(color_list)==class_num: break
    return color_list

def vis_result(image_3c, results, colorlist, CLASSES, result_path="", onScreen=False):
    boxes, masks, shape = results

    if masks.ndim == 2:
        masks = np.expand_dims(masks, axis=0).astype(np.float32)
    # Convert the image_3c color space from BGR to RGB
    image_3c = cv2.cvtColor(image_3c, cv2.COLOR_RGB2BGR)
    vis_img = image_3c.copy()
    mask_img = np.zeros_like(image_3c)
    cls_list = []
    center_list = []
    for box, mask in zip(boxes, masks):
        cls=int(box[-1])
        cls_list.append(cls)
        if(CLASSES[cls] != 'road'):
            continue
        dummy_img = np.zeros_like(image_3c)
        dummy_img[mask!=0] = colorlist[int(box[-1])] ## cls=int(box[-1])
        # mask_img[mask!=0] = colorlist[int(box[-1])] ## cls=int(box[-1])
        mask_img[mask!=0] = [255, 255, 255] ## cls=int(box[-1])
        centroid = np.mean(np.argwhere(dummy_img),axis=0)
        if np.isnan(centroid).all() == False:
            centroid_x, centroid_y = int(centroid[1]), int(centroid[0])
            center_list.append([centroid_x, centroid_y])
    vis_img = cv2.addWeighted(vis_img,0.5,mask_img,0.5,0)
    for i, box in enumerate (boxes):
        cls=int(box[-1])
        cv2.rectangle(vis_img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0,0,255),3,4)
        cv2.putText(vis_img, f"{CLASSES[cls]}:{round(box[4],2)}", (int(box[0]), int(box[1])), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    for j in range (len(center_list)):
        cv2.circle(vis_img, (center_list[j][0], center_list[j][1]), radius=5, color=(0, 0, 255), thickness=-1)
    vis_img = np.concatenate([image_3c, mask_img, vis_img],axis=1)
    if not onScreen:
        cv2.imwrite(f"./{result_path}/origin_image.jpg", image_3c)
        cv2.imwrite(f"./{result_path}/mask_image.jpg", mask_img)
        cv2.imwrite(f"./{result_path}/visual_image.jpg", vis_img)
    return mask_img, vis_img


class ImageFilter:
    def __init__(self):
        self.prev_small = None
        self.scale = 0.25      # 640×360 -> 160×90
        self.mad_threshold = 3 # ngưỡng khung không thay đổi
        self.check_every = 3
        self.skip_count = 0
        self.skip_max = 5
        self.frame_id = 0

    def __call__(self, frame):
        self.frame_id += 1

        # Chỉ check mỗi N frame (tăng hiệu suất)
        if self.frame_id % self.check_every != 0:
            return True

        # Convert nhanh sang grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Resize xuống size nhỏ (tăng tốc ~16 lần)
        small = cv2.resize(gray, (0,0), fx=self.scale, fy=self.scale)

        if self.prev_small is None:
            self.prev_small = small.copy()
            return True

        # Mean Absolute Difference (rất nhanh)
        mad = np.mean(cv2.absdiff(small, self.prev_small))

        if mad < self.mad_threshold:
            self.skip_count += 1
            if self.skip_count <= self.skip_max:
                return False

        # reset
        self.skip_count = 0
        self.prev_small = small.copy()
        return True


class Speed:
    @staticmethod
    def compute_speed(angle_deg, v_max, v_min, brake_max=1.0):
        angle_clamped = max(min(angle_deg, 25), -25)

        # Chuẩn hoá góc về [0,1]
        alpha = abs(angle_clamped) / 25.0

        # Phi tuyến bậc hai
        nonlinear = alpha ** 2.0

        # Tính tốc độ theo phi tuyến
        speed = v_max - nonlinear * (v_max - v_min)

        # # Tính phanh phi tuyến (nếu cần)
        # brake = nonlinear * brake_max

        return speed

    @staticmethod
    def speed_plus(unity_speed, angle, base_speed = 40, min_speed = 30):
        def calculate_speed(speed_received, min_speed):
            if(speed_received < min_speed*0.75):
                return 100
            elif(speed_received < min_speed*0.9):
                return 150
            else:
                return 200

        if abs(angle) >= 15:
            base_speed = 25
            min_speed = 23
        if(unity_speed <= min_speed and abs(angle) <= 5.0):
            return int(min_speed + calculate_speed(unity_speed, min_speed))
        if(unity_speed >= base_speed):
            return int(-50)
        return int(base_speed)
    
    @staticmethod
    def return_speed(prev_fps = 30):
        minspeed, basespeed = 0, 0
        if(prev_fps > 25):
            minspeed = 23
            basespeed = 25
        elif(prev_fps > 10):
            minspeed = 22
            basespeed = 24
        else:
            minspeed = 21
            basespeed = 23
        return minspeed, basespeed


class FuzzyPID:
    def __init__(self, kp_base=0.295, ki_base=0.0005, kd_base=0.145, offset = int(5), look_ahead = 0.4795):
        self.kp_base = kp_base
        self.ki_base = ki_base
        self.kd_base = kd_base
        self.prev_angle = 0.0
        self.offset = offset
        # self.interval = 0.060
        self.interval = 0.070

        # Lưu trữ trạng thái PID
        self.prev_error = 0
        self.integral = 0
        self.sto_integral = []
        self.prev_time = 0
        self.derivative = 0
        self.look_ahead = look_ahead
        src_pts = np.float32([
            [320*0.01, 320*0.75],
            [320*0.99, 320*0.75],
            [320*0.8,  320*0.35],
            [320*0.2,  320*0.35],
        ])
        dst_pts = np.float32([[0, 319],[319,319],[319,0],[0,0]])
        self.M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # ----------------------------
    #  HÀM THUỘC FUZZY
    # ----------------------------
    def fuzzify(self, x):
        """Trả về mức độ thuộc về 3 tập mờ: Negative, Zero, Positive"""
        neg = max(0, min(1, -x))
        zero = max(0, 1 - abs(x))
        pos = max(0, min(1, x))
        return neg, zero, pos

    # ----------------------------
    #  LUẬT FUZZY SỬA Kp, Ki, Kd
    # ----------------------------
    def fuzzy_rules(self, e_norm, de_norm):
        eN, eZ, eP = self.fuzzify(e_norm)
        dN, dZ, dP = self.fuzzify(de_norm)

        # Kp tăng khi lỗi lớn
        Kp_scale = (
            1.2 * (eN + eP) +
            1.0 * eZ
        )

        # Ki thấp để tránh tích lũy sai nhiều
        Ki_scale = (
            0.2 * eZ +
            0.0 * (eN + eP)
        )

        # Kd tăng khi đạo hàm lớn để giảm dao động
        Kd_scale = (
            1.2 * (dN + dP) +
            1.0 * dZ
        )

        return Kp_scale, Ki_scale, Kd_scale

    # ----------------------------
    #  TÍNH GÓC LÁI
    # ----------------------------
    def __call__(self, mask, image, debug = True, extreme_turn = False):
        return self.compute_steering(mask, image, debug, extreme_turn)
    
    def update_lookahead(self, look_ahead = 0.5, kd = 0.05):
        self.look_ahead = look_ahead
        self.kd_base = kd

    def warp_mask_to_bev(self, mask, dst_size=(255, 255)):

        bev_mask = cv2.warpPerspective(mask, self.M, dst_size,
                                    flags=cv2.INTER_NEAREST)
        return bev_mask
    
    # @staticmethod
    def check_road(self, mask, look_ahead = 0.5):
        h, w = mask.shape
        y_look = int(h*look_ahead)
        xs = np.where(mask[y_look] > 0)[0]
        if xs.size < 2:
            return False
        return True

    def return_size_road(self, mask, look_ahead = 0.5):
        h, w = mask.shape
        y_look = int(h*look_ahead)
        xs = np.where(mask[y_look] > 0)[0]
        return xs.size

    # @staticmethod
    def save_graph(self):
        error_indices = self.sto_integral
        error_indices = np.array(error_indices)
        data_points = np.arange(1, len(error_indices) + 1)

        # --- Bắt đầu Vẽ Biểu Đồ ---
        plt.figure(figsize=(10, 6)) # Thiết lập kích thước biểu đồ

        # Vẽ biểu đồ đường
        plt.plot(data_points, 
                error_indices, 
                label='Chỉ số Lỗi (Error Index)',
                color='red', 
                linestyle='-', 
                marker='o',
                markersize=6,
                linewidth=2)

        # Thêm các thành phần biểu đồ
        plt.title('Chi so Integral', fontsize=16) 
        plt.xlabel('Bước/Lần lặp (Iteration/Step)', fontsize=12) 
        plt.ylabel('Chi so integral', fontsize=12)            

        # Hiển thị chú thích (legend), lưới và điều chỉnh trục
        plt.legend()                                    
        plt.grid(True, linestyle='--', alpha=0.6) # Thêm lưới với nét đứt
        plt.xticks(data_points) # Đảm bảo các mốc trên trục X trùng với các điểm dữ liệu

        # Đánh dấu điểm lỗi thấp nhất (tuỳ chọn)
        min_error = error_indices.min()
        min_index = np.argmin(error_indices)
        plt.axhline(min_error, color='green', linestyle=':', linewidth=1.5, label=f'Lỗi Thấp Nhất: {min_error:.2f}')
        plt.annotate(f'Min: {min_error:.2f}', 
                    (data_points[min_index], min_error), 
                    textcoords="offset points", 
                    xytext=(0,10), 
                    ha='center', 
                    color='green', 
                    fontweight='bold')

        # Hiển thị Biểu Đồ
        plt.savefig('bieu_do_integral.png')

def compute_steering(self, mask, image, debug, extreme_turn = False, max_angle=25):
    look_ahead = self.look_ahead
    h, w = mask.shape
    center_img = w // 2
    y_look = int(h * look_ahead)

    # ---------- robust center estimation ----------
    def _row_center(y):
        if y < 0 or y >= h:
            return None, None
        xs = np.where(mask[y] > 0)[0]
        if xs.size >= 2:
            return int(xs[0]), int(xs[-1])
        return None, None

    centers = []
    weights = []

    la_mid = float(look_ahead)
    la_near = min(0.80, la_mid + 0.18)
    la_far  = max(0.30, la_mid - 0.18)

    for la, wt in [(la_near, 0.70), (la_mid, 0.45), (la_far, 0.25)]:
        y = int(h * la)
        xL, xR = _row_center(y)
        if xL is None:
            for dy in (5, -5, 10, -10, 15, -15):
                xL, xR = _row_center(y + dy)
                if xL is not None:
                    break
        if xL is not None:
            centers.append((xL + xR) // 2)
            weights.append(wt)

    if centers:
        center_mask = int(np.average(np.array(centers, dtype=np.float32),
                                     weights=np.array(weights, dtype=np.float32)))
        xL, xR = _row_center(y_look)
        if xL is None:
            half = int(0.22 * w)
            xL, xR = max(0, center_mask - half), min(w - 1, center_mask + half)
    else:
        # fallback: centroid in bottom ROI
        y0, y1 = int(h * 0.45), int(h * 0.93)
        roi = mask[y0:y1, :]
        ys, xs = np.where(roi > 0)
        if xs.size == 0:
            # try a higher ROI (camera mounted high / bottom missing)
            y0, y1 = int(h * 0.30), int(h * 0.93)
            roi = mask[y0:y1, :]
            ys, xs = np.where(roi > 0)
            if xs.size == 0:
                return 0, image
        center_mask = int(np.mean(xs))
        xL = int(np.min(xs))
        xR = int(np.max(xs))

    # ---------- error + PID ----------
    error = (center_mask - center_img) + self.offset

    if (self.check_road(mask, 0.3975) or extreme_turn):
        size_of_road = self.return_size_road(mask, 0.50)

        # Small lane bias only for "medium" widths (avoid intersections / very wide road)
        if (190 <= size_of_road <= int(0.80 * w)):
            error += 12

        tight = abs(error) > 0.25 * w
        Kp = self.kp_base * (1.25 if tight else 1.0)
        Ki = self.ki_base * (0.70 if tight else 1.0)
        Kd = self.kd_base * (1.20 if tight else 1.0)

        self.integral = self.integral + (error * self.interval)
        self.sto_integral.append(self.integral)

        derivative = (error - self.prev_error) / self.interval
        output = (Kp * error) + (Ki * self.integral) + (Kd * derivative)
        self.prev_error = error
    else:
        output = error

    output = math.atan((output) / max(1, (h - y_look))) * 100.0

    if debug:
        cv2.circle(image, (int(center_mask), int(y_look)), 6, (255, 0, 0), -1)
        cv2.circle(image, (int(center_img), int(y_look)), 6, (0, 0, 255), -1)
        cv2.line(image, (int(center_mask), int(y_look)), (int(center_img), int(y_look)), (0, 255, 0), 2)

    steering = float(np.clip(output, -max_angle, max_angle))
    # Slew-rate limit: allow faster response on sharp turns / large error
    err_norm = abs(error) / max(1.0, (0.35 * w))
    err_norm = float(np.clip(err_norm, 0.0, 1.0))
    base_delta = 4.0 + 4.0 * err_norm
    if extreme_turn or abs(error) > 0.28 * w:
        base_delta += 3.5
    max_delta = float(np.clip(base_delta, 3.0, 12.0))
    steering = float(np.clip(steering, self.prev_angle - max_delta, self.prev_angle + max_delta))
    self.prev_angle = steering

    return steering, image

FuzzyPID.compute_steering = compute_steering

class EMAFilter:
    def __init__(self, alpha, initial_value=0.0):
        self.alpha = alpha
        self.ema = initial_value  # EMA ban đầu

    def setZero(self):
        self.ema = 0.0

    def update(self, x):
        self.ema = self.alpha * x + (1 - self.alpha) * self.ema
        return self.ema

# CLASSES = ['go_straight', 'no_left', 'no_right', 'no_straight', 'road', 'stop_sign', 'turn_left', 'turn_right']
CLASSES = ['brige', 'go_straight', 'no_left', 'no_right', 'no_straight', 'road', 'stop_sign', 'traffic_light', 'turn_left', 'turn_right']
colorlist = gen_color(len(CLASSES))

rknn = RKNN()
ret = rknn.load_rknn('/home/orangepi/CDS_UTE_2025/best_11.rknn')
if ret != 0:
    print(f"❌ Load RKNN failed: {ret}")
    exit()

ret = rknn.init_runtime(target="rk3588")
if ret != 0:
    print(f"❌ Init runtime failed: {ret}")
    exit()
print('done')

def draw_graph(error_indices):
    # Giả sử đây là mảng chứa các chỉ số lỗi (Error Indices) của bạn
    # Ví dụ: lỗi giảm dần theo các lần lặp (epochs) trong machine learning
    # error_indices = np.array([1.5, 1.2, 0.9, 0.75, 0.6, 0.5, 0.45, 0.4, 0.38, 0.35])

    # Tạo mảng cho trục X (ví dụ: các bước, lần lặp, hoặc điểm dữ liệu)
    # Trục X sẽ có cùng số lượng phần tử với mảng lỗi, bắt đầu từ 1
    error_indices = np.array(error_indices)
    data_points = np.arange(1, len(error_indices) + 1)

    # --- Bắt đầu Vẽ Biểu Đồ ---
    plt.figure(figsize=(10, 6)) # Thiết lập kích thước biểu đồ

    # Vẽ biểu đồ đường
    plt.plot(data_points, 
            error_indices, 
            label='Chỉ số Lỗi (Error Index)',
            color='red', 
            linestyle='-', 
            marker='o',
            markersize=6,
            linewidth=2)

    # Thêm các thành phần biểu đồ
    plt.title('Xu Hướng Chỉ Số Lỗi qua các Bước', fontsize=16) 
    plt.xlabel('Bước/Lần lặp (Iteration/Step)', fontsize=12) 
    plt.ylabel('Chỉ số Lỗi', fontsize=12)            

    # Hiển thị chú thích (legend), lưới và điều chỉnh trục
    plt.legend()                                    
    plt.grid(True, linestyle='--', alpha=0.6) # Thêm lưới với nét đứt
    plt.xticks(data_points) # Đảm bảo các mốc trên trục X trùng với các điểm dữ liệu

    # Đánh dấu điểm lỗi thấp nhất (tuỳ chọn)
    min_error = error_indices.min()
    min_index = np.argmin(error_indices)
    plt.axhline(min_error, color='green', linestyle=':', linewidth=1.5, label=f'Lỗi Thấp Nhất: {min_error:.2f}')
    plt.annotate(f'Min: {min_error:.2f}', 
                (data_points[min_index], min_error), 
                textcoords="offset points", 
                xytext=(0,10), 
                ha='center', 
                color='green', 
                fontweight='bold')

    # Hiển thị Biểu Đồ
    plt.savefig('bieu_do.png')
    # plt.show() 

def smooth_binary_mask(bin_mask, 
                    close_kernel=5, open_kernel=3, 
                    blur_ksize=5, blur_sigma=0):
    """
    Args:
        bin_mask (np.ndarray): 2D uint8 binary mask (0 hoặc 255).
        close_kernel (int): size of kernel for closing.
        open_kernel (int): size of kernel for opening.
        blur_ksize (int): Gaussian blur kernel size (must be odd).
        blur_sigma (float): Gaussian blur sigma; 0 để tự tính theo ksize.
    Returns:
        np.ndarray: smoothed binary mask (0 hoặc 255).
    """
    bin_mask = (bin_mask * 255).astype(np.uint8)

    # 1) Morphological closing (đóng lỗ nhỏ)
    kern_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
    closed = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kern_close)
    
    # 2) Morphological opening (lọc nhiễu nhỏ)
    kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kern_open)
    
    # 3) Gaussian blur + threshold để làm mềm biên
    blurred = cv2.GaussianBlur(opened, (blur_ksize, blur_ksize), blur_sigma)
    # Threshold back to binary
    _, smooth_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    smooth_mask = (smooth_mask > 0).astype(np.uint8)
    return smooth_mask

def remove_small_masks_keep_largest(binary_mask):
    """
    binary_mask: numpy array 0/1
    return: mask 0/1 chỉ còn vùng lớn nhất
    """

    # B1: Đổi 0/1 -> 0/255
    mask_uint8 = (binary_mask * 255).astype(np.uint8)

    # B2: Tìm contour
    contours, _ = cv2.findContours(
        mask_uint8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return binary_mask  # không có gì thì trả về nguyên bản

    # B3: Tìm contour có diện tích lớn nhất
    largest_contour = max(contours, key=cv2.contourArea)

    # B4: Tạo mask rỗng và vẽ contour lớn nhất
    clean_mask = np.zeros_like(mask_uint8)
    cv2.drawContours(clean_mask, [largest_contour], -1, 255, thickness=-1)

    # B5: Đưa về dạng 0/1
    clean_mask = (clean_mask > 0).astype(np.uint8)

    return clean_mask

def detect_traffic_light_color(frame, bbox):
    """
    bbox: (x1, y1, x2, y2)
    return: "red", "yellow", "green", or "unknown"
    """

    x1, y1, x2, y2 = bbox

    # 1. Cắt ROI
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return "unknown"

    # 2. Chuyển sang HSV
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # 3. Khai báo dải màu
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    lower_yellow = np.array([15, 120, 120])
    upper_yellow = np.array([35, 255, 255])

    lower_green = np.array([40, 70, 70])
    upper_green = np.array([85, 255, 255])

    # 4. Tạo mask cho từng màu
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # 5. Đếm số pixel mỗi màu
    red_pixels = cv2.countNonZero(mask_red)
    yellow_pixels = cv2.countNonZero(mask_yellow)
    green_pixels = cv2.countNonZero(mask_green)

    # 6. So sánh
    max_pixels = max(red_pixels, yellow_pixels, green_pixels)

    if max_pixels < 50:   # ngưỡng nhiễu
        return "unknown"
    elif max_pixels == red_pixels:
        return "red"
    elif max_pixels == yellow_pixels:
        return "yellow"
    elif max_pixels == green_pixels:
        return "green"

# ==========================
# 2. LẤY CENTERLINE pts
# ==========================
def centerline_by_column_sampling(mask, n_strips=150):
    """
    Chia ảnh ra n_strips dải ngang từ dưới lên, 
    với mỗi dải tìm centroid của vùng trắng.
    => Trả về pts: mảng Nx2 [x,y]
    """
    h, w = mask.shape
    ys = np.linspace(int(h*0.845), int(h*0.3), n_strips).astype(int)

    pts = []
    for i in range(len(ys)-1):
        y0, y1 = ys[i+1], ys[i]
        strip = mask[y0:y1, :]

        coords = cv2.findNonZero(strip)
        if coords is not None:
            coords = coords.reshape(-1,2)  # (x,y) local
            cx = coords[:,0].mean()
            cy = (y0 + y1) / 2.0
            pts.append([cx, cy])

    return np.array(pts)   # shape (N,2)


# ==========================
# 3. TÍNH CURVATURE CÓ DẤU
# ==========================
def signed_curvature(pts):
    """
    Tính độ cong có dấu từ centerline.
    κ > 0: cong trái
    κ < 0: cong phải
    """
    pts = np.array(pts)
    x = pts[:,0]
    y = pts[:,1]

    dx  = np.gradient(x)
    dy  = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    eps = 1e-6
    denom = (dx*dx + dy*dy)**1.5 + eps

    k = (dx * ddy - dy * ddx) / denom
    return k


# ==========================
# 4. TRẢ VỀ THÔNG TIN CÓ ÍCH
# ==========================
def curvature_info(mask):
    """Pipeline hoàn chỉnh: mask -> centerline -> signed curvature"""
    # mask = preprocess_mask(mask)
    pts = centerline_by_column_sampling(mask)

    if len(pts) < 5:
        return None, None

    k = signed_curvature(pts)

    # cong trái phải thể hiện tại đoạn gần xe nhất (điểm cuối của pts)
    k_last = k[0]        # gần đáy ảnh nhất
    k_far  = k[-1]       # xa hơn

    return k, pts

#Use
pid = FuzzyPID()
image_filter = ImageFilter()
ema = EMAFilter(alpha=0.2, initial_value=0.0)
# imu = None
# bridge_proc = None
imu = BNO055Compass()
bridge_proc = BridgeProcessor()

#flag
reverse_flag = False
count_skip = 0

if __name__ == "__main__":
    # --- VIDEO WRITER (lấy từ file pasted) ---
    writer = None
    video_path = None
    if SAVE_VIDEO:
        os.makedirs(VIDEO_DIR, exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S')
        video_path = os.path.join(VIDEO_DIR, f'drive_{ts}.avi')
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(video_path, fourcc, VIDEO_FPS, (input_width * 3, input_height))
        if writer.isOpened():
            print('Đang ghi video vào:', video_path)
        else:
            print('Không mở được VideoWriter, sẽ không ghi video.')
            writer = None

    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    # cam = cv2.VideoCapture("/home/orangepi/Desktop/test2/output_day2.mp4")
    if not cam.isOpened():
        print("❌ Không mở được camera.")
        exit()

    frameWidth = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    frameHeight = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frameRate = int(cam.get(cv2.CAP_PROP_FPS))

    print(f"Frame-Width:{frameWidth}\t Frame-Height:{frameHeight}\tFrame-Rate:{frameRate}")
    prev_fps = 30
    prev_speed = 0
    prev_angle = 0

    fps_hist = deque(maxlen=50)
    frame_count = 0

    angles = []
    angle, speed = 0, 0
    # state = "ready"
    state = "normal"


    MIN_FWD_SPEED = 15.0  # không cho speed tiến xuống dưới 15 (tránh hụt xung động cơ)
    #bridge
    bridge_init = False
    state_bridge = None
    bridge_flag = False
    no_mask = False
    count_stop = 0

    #Traffic light
    isTrafficLight = False
    isFirstTime = False

    #Turn Right Flag
    isTurnRight = False

    #stop
    stop_flag = False

    # ================== TURN BY TRAFFIC SIGN @ INTERSECTION ==================
    # Action signs: lệnh rẽ / đi thẳng
    ACTION_LABELS = {"turn_left", "turn_right", "go_straight"}
    # Prohibited signs: cấm rẽ / cấm đi thẳng
    FORBID_LABELS = {"no_left", "no_right", "no_straight"}

    SIGN_MIN_CONF = 0.55
    SIGN_MIN_AREA_RATIO = 0.0006
    SIGN_ROI_YMAX = 0.70
    SIGN_WIN = 8

    SIGN_REQ = 5        # số frame vote để chốt action sign
    FORBID_REQ = 4      # số frame vote để chốt forbid sign
    SIGN_TTL_SEC = 3.0
    FORBID_TTL_SEC = 6.0

    INTERSECTION_MID_RATIO = 0.84   # road width ratio at y=0.50
    INTERSECTION_NEAR_RATIO = 0.92  # road width ratio at y=0.68
    INTERSECTION_STABLE_FRAMES = 3

    PRE_TURN_STRAIGHT_SEC = 0.75    # đi thẳng trước khi bẻ, tránh cắt vào trụ biển
    CROSS_YAW_KP = 0.35
    CROSS_MAX_STEER = 10.0

    APPROACH_SPEED = 20
    CROSS_SPEED = 20
    CROSS_TIME_SEC = 1.15

    TURN_SPEED = 17
    TURN_STEER = 22
    TURN_TARGET_DEG = 85.0
    TURN_MIN_TIME = 0.6
    TURN_MAX_TIME = 2.6
    EXIT_COOLDOWN_SEC = 1.2

    sign_hist = deque(maxlen=SIGN_WIN)          # str hoặc None
    forbid_hist = deque(maxlen=SIGN_WIN)        # set[str]
    pending_intent = None                       # "turn_left"/"turn_right"/"go_straight"
    pending_intent_deadline = 0.0
    pending_forbid = set()                      # {"no_left", ...}
    pending_forbid_deadline = 0.0

    exec_intent = None
    turn_start_t = 0.0
    turn_start_heading = None
    cross_start_t = 0.0
    cross_start_heading = None
    cooldown_until = 0.0
    intersection_cnt = 0

    def _wrap180(deg):
        return (deg + 180.0) % 360.0 - 180.0

    def _turn_progress(cur_heading, start_heading, dir_sign):
        if cur_heading is None or start_heading is None:
            return None
        delta = _wrap180(cur_heading - start_heading)
        return delta * dir_sign

    def _majority_label(hist):
        cnt = {}
        for x in hist:
            if not x:
                continue
            cnt[x] = cnt.get(x, 0) + 1
        if not cnt:
            return None, 0
        lab = max(cnt.items(), key=lambda kv: kv[1])[0]
        return lab, cnt[lab]

def _estimate_branches(mask_bin):
    """Ước lượng nhánh trái/thẳng/phải ở giao lộ từ road mask (BEV).
    Trả về dict: {'left':bool,'straight':bool,'right':bool,'scores':(l,m,r)}.
    scores nằm trong [0,1] là mật độ road trong từng vùng (cao hơn => nhánh rõ hơn).
    """
    try:
        m = (mask_bin > 0).astype(np.uint8) * 255
        bev = pid.warp_mask_to_bev(m, dst_size=(255, 255))
        bev = (bev > 0).astype(np.uint8)
        h, w = bev.shape

        # Kết hợp 2 ROI: xa + gần để bắt nhánh chắc hơn
        y0f, y1f = int(h * 0.08), int(h * 0.58)   # far ROI
        y0n, y1n = int(h * 0.42), int(h * 0.92)   # near ROI

        roi_f = bev[y0f:y1f, :] if (y1f > y0f) else bev
        roi_n = bev[y0n:y1n, :] if (y1n > y0n) else bev

        if roi_f.size == 0:
            roi_f = bev
        if roi_n.size == 0:
            roi_n = bev

        def _scores(roi):
            l = float(np.mean(roi[:, :int(w * 0.33)]))
            m_ = float(np.mean(roi[:, int(w * 0.33):int(w * 0.66)]))
            r = float(np.mean(roi[:, int(w * 0.66):]))
            return l, m_, r

        lf, mf, rf = _scores(roi_f)
        ln, mn, rn = _scores(roi_n)

        # Weighted combine (ưu tiên near để bắt nhánh T-junction)
        l = 0.45 * lf + 0.55 * ln
        m_ = 0.45 * mf + 0.55 * mn
        r = 0.45 * rf + 0.55 * rn

        th = 0.030  # ngưỡng mềm
        return {
            'left': l > th,
            'straight': m_ > th,
            'right': r > th,
            'scores': (float(l), float(m_), float(r))
        }
    except Exception:
        return {'left': False, 'straight': True, 'right': False, 'scores': (0.0, 0.0, 0.0)}

def _resolve_action(intent, forbids, branches):
    """Quyết định hành động cuối cùng dựa trên (intent) và biển cấm.
    Quy tắc quan trọng:
    - Nếu có 'no_straight' => KHÔNG được trả về 'go_straight' (trừ khi cả trái/phải đều bị cấm).
    - Biển cấm không nên phụ thuộc quá chặt vào phát hiện nhánh (branches bool) vì BEV có thể nhiễu.
    """
    forbids = set(forbids or [])
    branches = branches or {'left': False, 'straight': True, 'right': False, 'scores': (0.0, 0.0, 0.0)}
    l_score, m_score, r_score = branches.get('scores', (0.0, 0.0, 0.0))

    def not_forbidden(act):
        if act == "turn_left":
            return "no_left" not in forbids
        if act == "turn_right":
            return "no_right" not in forbids
        if act == "go_straight":
            return "no_straight" not in forbids
        return True

    def branch_score(act):
        if act == "turn_left":
            return float(l_score)
        if act == "turn_right":
            return float(r_score)
        if act == "go_straight":
            return float(m_score)
        return 0.0

    def allowed(act):
        # Với action sign: vẫn ưu tiên nhánh tồn tại (bool) để tránh rẽ vào tường.
        # Với biển cấm: sẽ có logic riêng bên dưới, không lệ thuộc allowed() quá chặt.
        if not not_forbidden(act):
            return False
        if act == "turn_left":
            return bool(branches.get('left', False))
        if act == "turn_right":
            return bool(branches.get('right', False))
        if act == "go_straight":
            return bool(branches.get('straight', True))
        return False

    # 1) Có intent (từ biển chỉ dẫn)
    if intent:
        if allowed(intent):
            return intent

        # intent bị cấm / nhánh không tồn tại => chọn phương án thay thế
        # Ưu tiên phương án không bị cấm và có score nhánh cao hơn
        candidates = []
        for cand in ("turn_left", "turn_right", "go_straight"):
            if cand == intent:
                continue
            if not not_forbidden(cand):
                continue
            candidates.append((cand, branch_score(cand)))

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0]

        return None

    # 2) Không có intent, chỉ có biển cấm
    if forbids:
        # Cấm đi thẳng => PHẢI rẽ trái/phải (nếu có thể)
        if "no_straight" in forbids:
            can_left = ("no_left" not in forbids)
            can_right = ("no_right" not in forbids)

            # Nếu cả trái và phải đều bị cấm, buộc phải đi thẳng (fallback)
            if (not can_left) and (not can_right):
                return "go_straight"

            # Nếu chỉ còn 1 hướng hợp lệ => rẽ hướng đó luôn
            if can_left and (not can_right):
                return "turn_left"
            if can_right and (not can_left):
                return "turn_right"

            # Cả 2 hướng đều hợp lệ: chọn theo score nhánh (ưu tiên nhánh rõ hơn)
            if r_score >= l_score:
                return "turn_right"
            else:
                return "turn_left"

        # Cấm rẽ trái => ưu tiên rẽ phải, nếu không thì đi thẳng
        if "no_left" in forbids:
            if "no_right" not in forbids:
                return "turn_right"
            return "go_straight"

        # Cấm rẽ phải => ưu tiên rẽ trái, nếu không thì đi thẳng
        if "no_right" in forbids:
            if "no_left" not in forbids:
                return "turn_left"
            return "go_straight"

        # Nếu chỉ cấm 1 thứ gì đó khác, vẫn đi thẳng nếu không bị cấm
        if not_forbidden("go_straight"):
            return "go_straight"

    return None


    time.sleep(2.0)

    try:
        #Loop
        while True:
            ret, image = cam.read()
            if not ret:
                print("❌ Không nhận được frame từ camera.")
                control(0, 0)
                continue

            if not image_filter(image):
                continue

            if reverse_flag and count_skip <= 10:
                count_skip += 1
            else:
                reverse_flag = False
                count_skip = 0

            # image = cv2.undistort(image, mtx, dist, None, new_mtx)
            

            #Calculate Time
            start_time = time.time()    
            
            image_3c = image
            image_4c, image_3c = preprocess(image_3c, input_height, input_width)
            outputs = rknn.inference(inputs=[image_3c])

            results = postprocess(outputs, image_4c, image_3c, conf_thres, iou_thres, classes=len(CLASSES)) ##[box,mask,shape]
            results = results[0]              ## batch=1
            boxes, masks, shape = results

            end_time = time.time()
            elapsed = end_time - start_time
            fps = 1 / elapsed if elapsed > 0 else 0
            prev_fps = fps
            
            if isinstance(masks, np.ndarray):
                mask_img, vis_img = vis_result(image_3c, results, colorlist, CLASSES, onScreen=True)
                mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY) / 255.0
                mask_img = remove_small_masks_keep_largest(mask_img)
                mask_img = smooth_binary_mask(mask_img, close_kernel=7, open_kernel=5, blur_ksize=7)
                now = time.time()

                # --- SIGN LATCH (action + forbid) ---
                seen_bridge = False
                seen_stop = False
                cand_label = None
                best_score = -1.0
                frame_forbids = set()
                for box in boxes:
                    cls = int(box[-1])
                    label = CLASSES[cls]
                    if label == "brige":
                        seen_bridge = True
                    elif label == "stop_sign":
                        seen_stop = True
                
                    # chung điều kiện lọc bbox cho biển báo
                    if (label not in ACTION_LABELS) and (label not in FORBID_LABELS):
                        continue
                    conf = float(box[4]) if len(box) >= 6 else 1.0
                    if conf < SIGN_MIN_CONF:
                        continue
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    if y2 > int(frameHeight * SIGN_ROI_YMAX):
                        continue
                    area_ratio = ((x2 - x1) * (y2 - y1)) / float(frameWidth * frameHeight + 1e-6)
                    if area_ratio < SIGN_MIN_AREA_RATIO:
                        continue
                
                    if label in FORBID_LABELS:
                        frame_forbids.add(label)
                        continue
                
                    # action sign: chọn best theo conf + area
                    score = conf * (1.0 + 2.0 * area_ratio)
                    if score > best_score:
                        best_score = score
                        cand_label = label

                sign_hist.append(cand_label)
                forbid_hist.append(frame_forbids)

                # Expire pending intent / forbid
                if pending_intent is not None and now > pending_intent_deadline:
                    pending_intent = None
                if pending_forbid and now > pending_forbid_deadline:
                    pending_forbid = set()

                stable_label, stable_count = _majority_label(sign_hist)
                if stable_label in ACTION_LABELS and stable_count >= SIGN_REQ and now >= cooldown_until:
                    pending_intent = stable_label
                    pending_intent_deadline = now + SIGN_TTL_SEC
                print(f"✅ LATCH intent: {stable_label} ({stable_count}/{SIGN_WIN})")

                stable_forbids = set()
                for fb in FORBID_LABELS:
                    cnt = 0
                    for s in forbid_hist:
                        if fb in s:
                            cnt += 1
                    if cnt >= FORBID_REQ:
                        stable_forbids.add(fb)
                if stable_forbids and now >= cooldown_until:
                    pending_forbid = stable_forbids
                    pending_forbid_deadline = now + FORBID_TTL_SEC
                print(f"🚫 LATCH forbid: {sorted(list(stable_forbids))}")

                # Intersection detector (wide road at mid + near rows; more reliable than a single row)
                mh, mw = mask_img.shape
                mid_th  = int(mw * INTERSECTION_MID_RATIO)
                near_th = int(mw * INTERSECTION_NEAR_RATIO)

                road_w_mid  = pid.return_size_road(mask_img, 0.50)
                road_w_near = pid.return_size_road(mask_img, 0.68)

                wide_now = (road_w_mid >= mid_th) and (road_w_near >= near_th)
                if wide_now:
                    intersection_cnt = min(intersection_cnt + 1, 999)
                else:
                    intersection_cnt = max(intersection_cnt - 1, 0)
                is_intersection = intersection_cnt >= INTERSECTION_STABLE_FRAMES



                #Update IMU
                # euler = imu.get_euler_angles()
                
                if state == "ready":
                    for i, box in enumerate(boxes):
                        cls = int(box[-1])
                        if CLASSES[cls] == "traffic_light":
                            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                            color = detect_traffic_light_color(image_3c, (x1, y1, x2, y2))
                            print("\t\t\t", color)
                            if color == "green":
                                state = "normal"
                            else:
                                speed = 0
                                angle = 0
                elif state == "normal":
                    # Priority: bridge / stop. Turning uses pending_intent (latched above) + intersection.
                    if seen_bridge:
                        state = "bridge"
                        bridge_init = False
                    elif seen_stop:
                        state = "stop"
                        stop_flag = False
                    # Quyết định hành động ở giao lộ (intent + biển cấm)
                    branches = None
                    desired_action = None
                    if is_intersection or (pending_intent is not None) or (len(pending_forbid) > 0):
                        branches = _estimate_branches(mask_img)
                        desired_action = _resolve_action(pending_intent, pending_forbid, branches)

                    if is_intersection and (desired_action is None) and now >= cooldown_until:
                        # Không có lệnh/biển cấm đủ chắc => đi thẳng qua giao lộ (giữ heading để tránh drift)
                        cross_start_t = now
                        cross_start_heading = None
                        euler = imu.get_euler_angles()
                        if euler:
                            cross_start_heading = float(euler[0])
                        state = "crossing"

                    elif is_intersection and (desired_action is not None) and now >= cooldown_until:
                        exec_intent = desired_action
                        # consume latched signs
                        pending_intent = None
                        pending_intent_deadline = 0.0
                        pending_forbid = set()
                        pending_forbid_deadline = 0.0
                        sign_hist.clear()
                        forbid_hist.clear()
                        turn_start_t = now
                        turn_start_heading = None
                        euler = imu.get_euler_angles()
                        if euler:
                            turn_start_heading = float(euler[0])
                        state = "turning"
                
                    if state == "normal":
                        if pid.check_road(mask_img, 0.6):
                            angle, vis_img = pid(mask_img, vis_img, debug=False)
                            minspeed, basespeed = Speed.return_speed(prev_fps)
                            speed = Speed.compute_speed(angle, basespeed, minspeed)
                            if (pending_intent is not None) or (len(pending_forbid) > 0):
                                speed = min(speed, APPROACH_SPEED)
                        else:
                            if prev_angle <= -7.5:
                                # control(-10, 25)
                                # time.sleep(0.25)
                                # control(0, 25)
                                speed = -15
                                angle = -20
                                # reverse_flag = True
                            elif prev_angle >= 7.5:
                                speed = -15
                                angle = 20
                                # reverse_flag = True
                            else:
                                control(0, 0)
                    else:
                        # Give first command immediately (rest handled in state == 'turning')
                        if exec_intent == "go_straight":
                            speed = CROSS_SPEED
                            angle = 0
                        elif exec_intent == "turn_right":
                            speed = TURN_SPEED
                            angle = TURN_STEER   # control(speed, -angle) => steer = -TURN_STEER
                        elif exec_intent == "turn_left":
                            speed = TURN_SPEED
                            angle = -TURN_STEER  # control(speed, -angle) => steer = +TURN_STEER
                        else:
                            speed = 0
                            angle = 0
                elif state == "turning":
                    elapsed_turn = now - turn_start_t

                    # Read heading (optional). If IMU is unavailable, fallback to time-based.
                    cur_heading = None
                    euler = imu.get_euler_angles()
                    if euler:
                        cur_heading = float(euler[0])
                        if turn_start_heading is None:
                            turn_start_heading = cur_heading

                    if exec_intent == "go_straight":
                        speed = CROSS_SPEED
                        angle = 0
                        if elapsed_turn >= CROSS_TIME_SEC:
                            state = "normal"
                            exec_intent = None
                            cooldown_until = now + EXIT_COOLDOWN_SEC
                            intersection_cnt = 0
                    else:
                        # Pre-turn straight to avoid cutting corner into the sign pole
                        if elapsed_turn < PRE_TURN_STRAIGHT_SEC:
                            steer_cmd = 0.0
                            if cur_heading is not None and turn_start_heading is not None:
                                yaw_err = _wrap180(cur_heading - turn_start_heading)
                                steer_cmd = float(np.clip(-CROSS_YAW_KP * yaw_err, -CROSS_MAX_STEER, CROSS_MAX_STEER))

                            speed = CROSS_SPEED
                            angle = -steer_cmd  # control(speed, -angle) => steer_cmd
                            done = False
                        else:
                            turn_elapsed = elapsed_turn - PRE_TURN_STRAIGHT_SEC

                            steer_cmd = 0.0
                            if exec_intent == "turn_left":
                                steer_cmd = float(TURN_STEER)
                            elif exec_intent == "turn_right":
                                steer_cmd = -float(TURN_STEER)

                            speed = TURN_SPEED
                            angle = -steer_cmd  # control(speed, -angle) => steer_cmd

                            done = False
                            if turn_elapsed >= TURN_MIN_TIME:
                                if cur_heading is not None and turn_start_heading is not None:
                                    dir_sign = 1 if exec_intent == "turn_left" else -1
                                    prog = _turn_progress(cur_heading, turn_start_heading, dir_sign)
                                    if prog is not None and prog >= TURN_TARGET_DEG:
                                        done = True
                                if turn_elapsed >= TURN_MAX_TIME:
                                    done = True

                        if done:
                            state = "normal"
                            exec_intent = None
                            cooldown_until = now + EXIT_COOLDOWN_SEC
                            intersection_cnt = 0

                elif state == "crossing":
                    elapsed_cross = now - cross_start_t

                    # Heading hold (optional). If IMU missing, just keep steer = 0
                    cur_heading = None
                    euler = imu.get_euler_angles()
                    if euler:
                        cur_heading = float(euler[0])
                        if cross_start_heading is None:
                            cross_start_heading = cur_heading

                    steer_cmd = 0.0
                    if cur_heading is not None and cross_start_heading is not None:
                        yaw_err = _wrap180(cur_heading - cross_start_heading)
                        steer_cmd = float(np.clip(-CROSS_YAW_KP * yaw_err, -CROSS_MAX_STEER, CROSS_MAX_STEER))

                    speed = CROSS_SPEED
                    angle = -steer_cmd  # control(speed, -angle) => steer_cmd

                    if elapsed_cross >= CROSS_TIME_SEC:
                        state = "normal"
                        cooldown_until = now + EXIT_COOLDOWN_SEC
                        intersection_cnt = 0


                elif state == "bridge":
                    # if bridge_init == False:
                        # imu = BNO055Compass()
                        # bridge_proc = BridgeProcessor()
                        # bridge_init = True
                    if pid.check_road(mask_img, 0.7):
                        # 1. Đọc dữ liệu cảm biến
                        euler = imu.get_euler_angles()

                        if euler:
                            heading, roll, pitch = euler
                            
                            # Lưu ý: Kiểm tra chiều lắp cảm biến của bạn!
                            # Nếu ngóc đầu lên mà pitch bị âm, hãy đổi dấu: pitch = -pitch
                            
                            # 2. Đưa vào bộ xử lý cầu
                            control_data = bridge_proc.update(pitch)
                            
                            # 3. Lấy kết quả để điều khiển
                            state_bridge = control_data["state"]
                            speed_k = control_data["speed_coeff"]
                            roi_adj = control_data["roi_offset"]
                            f_pitch = control_data["pitch_filtered"]

                            if state_bridge == "TOP":
                                pid.update_lookahead(look_ahead = 0.55)
                                if bridge_flag == False:
                                    ema.setZero()
                                    control(-7.5, 0)
                                    time.sleep(0.75)
                                bridge_flag = True
                            elif state_bridge == "NORMAL" and bridge_flag == True:
                                # control(-5, 0)
                                # time.sleep(1.0)
                                # control(0, 0)
                                pid.update_lookahead(look_ahead = 0.5, kd = 0.05)
                                state = "normal"
                                no_mask = False
                                bridge_flag = False
                                count_stop = 0
                            elif state_bridge == "UP":
                                pid.update_lookahead(look_ahead = 0.55)
                                # boxes, _, _ = results
                                # for i, box in enumerate(boxes):
                                #     cls = int(box[-1])
                                #     if CLASSES[cls] == "brige":
                                #         # bridge_flag = True
                                #         bridge_proc.update_state("TOP")
                            elif state_bridge == "DOWN":
                                if count_stop == 0:
                                    pid.update_lookahead(look_ahead = 0.625)
                                count_stop += 1
                                speed = 0
                                if count_stop == 2:
                                    control(-10, 0)
                                    time.sleep(1.0)
                                    control(0, 0)

                            if no_mask == True:
                                ema.setZero()
                                control(-5, 0)
                                time.sleep(0.5)
                                no_mask = False
                            
                            angle, vis_img = pid(mask_img, vis_img, debug=False, extreme_turn = True)
                            minspeed, basespeed = Speed.return_speed(prev_fps)
                            speed = Speed.compute_speed(angle, basespeed, minspeed)
                            speed *= speed_k

                            # --- ĐIỀU KHIỂN XE CỦA BẠN ---
                            # Ví dụ: set_motor_speed(BASE_SPEED * speed_k)
                            # Ví dụ: set_camera_roi(DEFAULT_ROI_Y + roi_adj)

                            # In debug gọn gàng
                            vis_img = cv2.putText(vis_img, f"State: {state_bridge:<7} | Pitch: {pitch:5.1f}°->{f_pitch:5.1f}° | Speed x{speed_k} | ROI {roi_adj:+d}",
                                                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        
                        else:
                            print("⚠️ Sensor read failed")
                            angle, vis_img = pid(mask_img, vis_img, debug=False, extreme_turn = True)
                            minspeed, basespeed = Speed.return_speed(prev_fps)
                            speed = Speed.compute_speed(angle, basespeed, minspeed)
                    else:
                        if state_bridge == "UP":
                            boxes, _, _ = results
                            for i, box in enumerate(boxes):
                                cls = int(box[-1])
                                if CLASSES[cls] == "brige":
                                    bridge_flag = True
                        no_mask = True
                        speed = prev_speed
                        angle = -prev_angle
                elif state == "stop":
                    if pid.check_road(mask_img, 0.425) and stop_flag == False:
                        angle, vis_img = pid(mask_img, vis_img, debug=False)
                        minspeed, basespeed = Speed.return_speed(prev_fps)
                        speed = Speed.compute_speed(angle, basespeed, minspeed)
                    else:
                        if stop_flag == False:
                            control(-5, 0)
                            time.sleep(0.5)
                        stop_flag = True
                        angle = 0
                        speed = 0
                #Control
                angle = round(angle, 2)
                speed = ema.update(speed)
                speed = round(speed, 2)


                # Clamp forward speed to avoid motor stall
                if speed > 0 and speed < MIN_FWD_SPEED and state not in ("stop", "ready") and not (state == "bridge" and state_bridge == "DOWN"):
                    speed = MIN_FWD_SPEED
                #Control
                control(speed, -angle)
                prev_angle = -angle
                prev_speed = speed
                # angle = ema.update(angle)
                #Add angle
                angles.append(-angle)
                # === FPS & RECORD VIDEO (style pasted) ===
                fps_hist.append(float(fps))
                frame_count += 1
                avg_fps = sum(fps_hist) / max(len(fps_hist), 1)

                steer_cmd = -angle
                overlay_text = f'FPS: {avg_fps:.1f} | state={state} | speed={speed:.1f} | steer={steer_cmd:.1f}'
                cv2.putText(
                    vis_img,
                    overlay_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                if writer is not None:
                    writer.write(vis_img)

                if frame_count % LOG_EVERY_N == 0:
                    print(f'[FPS] ~{avg_fps:.1f} | state={state} | speed={speed:.1f} | steer={steer_cmd:.1f}')
            elif state == "normal":
                if prev_angle < -7.5:
                    control(-10, 25)
                    time.sleep(0.25)
                    control(0, 25)
                    reverse_flag = True
                elif prev_angle > 7.5:
                    control(-10, -25)
                    time.sleep(0.25)
                    control(0, -25)
                    reverse_flag = True
                else:
                    control(0, 0)
                # control(0, 0)
            elif state == "bridge":
                control(prev_speed, prev_angle)
            else:
                control(0, 0)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                control(0, 0)
                break
            # time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n🛑 Client stopped.")
    finally:
        control(0, 0)
        cam.release()
        rknn.release()
        close_serial()
        if writer is not None:
            writer.release()
            if video_path is not None:
                print('Đã lưu video tại:', video_path)
        cv2.destroyAllWindows()
