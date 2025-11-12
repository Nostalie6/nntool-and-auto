import os
import logging
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import numpy as np
from PIL import Image

def log_summary(logger, summ_stats):
    names = [
        "Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = ",
        "Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = ",
        "Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = ",
        "Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = ",
        "Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = ",
        "Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = ",
        "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = ",
        "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = ",
        "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = ",
        "Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = ",
        "Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = ",
        "Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = ",
    ]
    for name, stat in zip(names, summ_stats):
        logger.info(f"{name} {stat:.3f}")

def get_logger(log_file):
    logging.basicConfig(level=logging.INFO, handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ])
    logger = logging.getLogger(f"Test Imagenet on {os.path.splitext(os.path.split(log_file)[-1])[0]}")
    return logger

def import_coco(coco_ann_file):
    coco = COCO(coco_ann_file)
    catIds = coco.getCatIds()
    imgIds = coco.getImgIds()
    return coco, imgIds, catIds

def eval_coco(coco, cocoDt, imgIds):
    cocoEval = COCOeval(coco, cocoDt, "bbox")
    cocoEval.params.imgIds  = imgIds
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()
    return cocoEval

def test_coco_tflite(model_path, coco_path, coco_ann_file, log_file, mean=127.5, std=127.5):
    import tensorflow as tf
    logger = get_logger(log_file)
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    logger.info('Input details: ')
    for in_d in input_details:
        logger.info(in_d)
    logger.info('Output details: ')
    for in_d in output_details:
        logger.info(in_d)

    scale, zero_point = input_details[0]['quantization']
    H, W = input_details[0]['shape'][1], input_details[0]['shape'][2]

    coco, imgIds, catIds = import_coco(coco_ann_file)

    final_res = []
    for imgId in tqdm(imgIds):
        coco_img = coco.loadImgs(imgId)[0]
        img_path = f"{coco_path}/{coco_img['file_name']}"
        org_img = Image.open(img_path).convert("RGB")

        org_w, org_h = org_img.size

        img = org_img.resize((W, H))

        input_array = np.array(img)
        input_array = (input_array - mean) / std
        if scale != 0.0:
            input_array = np.array(np.floor(input_array / scale + 0.5) + zero_point).astype(input_details[0]['dtype'])
        interpreter.set_tensor(input_details[0]['index'], input_array.reshape(input_details[0]['shape']))
        interpreter.invoke()
        pred_bboxes = interpreter.get_tensor(output_details[0]['index']).reshape(-1, 4)
        pred_classes = interpreter.get_tensor(output_details[1]['index']).flatten()
        pred_scores = interpreter.get_tensor(output_details[2]['index']).flatten()
        num_pred = int(interpreter.get_tensor(output_details[3]['index']).flatten()[0])
        pred_anns = []
        for i in range(num_pred):
            ymin, xmin, ymax, xmax = pred_bboxes[i]
            pred_anns.append(
                {
                    "image_id": coco_img["id"],
                    "category_id": int(pred_classes[i]) + 1,
                    "bbox": [xmin*org_w, ymin*org_h, (xmax-xmin)*org_w, (ymax-ymin)*org_h],
                    "score": pred_scores[i]
                }
            )

        # SHOW Image ground truth and preicted bboxes
        #annIds = coco.getAnnIds(imgIds=coco_img['id'], catIds=catIds, iscrowd=None)
        #anns = coco.loadAnns(annIds)
        #plt.figure(); plt.imshow(org_img); plt.axis('off')
        #draw_bboxes(anns)
        #plt.figure(); plt.imshow(org_img); plt.axis('off')
        #draw_bboxes(pred_anns)
        #break
        for pred in pred_anns:
            final_res.append(pred)

    cocoDt = coco.loadRes(final_res)
    cocoRes = eval_coco(coco, cocoDt, imgIds)
    log_summary(logger, cocoRes.stats)


def test_coco_nntool(G, coco_path, coco_ann_file, log_file, mean=127.5, std=127.5, quantized_inference=True, transpose_to_chw=False):
    logger = get_logger(log_file)
    logger.info(G.show())
    if quantized_inference:
        logger.info(G.qshow())

    H, W = G[0].in_dims[0].h, G[0].in_dims[0].w
    coco, imgIds, catIds = import_coco(coco_ann_file)

    final_res = []
    for imgId in tqdm(imgIds):
        coco_img = coco.loadImgs(imgId)[0]
        img_path = f"{coco_path}/{coco_img['file_name']}"
        org_img = Image.open(img_path).convert("RGB")

        org_w, org_h = org_img.size

        img = org_img.resize((W, H))

        input_array = np.array(img)
        input_array = (input_array - mean) / std
        if transpose_to_chw:
            input_array = input_array.transpose((2, 0, 1))

        outputs = G.execute(input_array, dequantize=quantized_inference)
        bboxes, classes, scores = [
            outputs[graph_out.step_idx][0] for graph_out in G.outputs()]

        pred_anns = []
        score_thr = 0
        for bbox, class_id, score in zip(bboxes, classes, scores):
            if score <= score_thr:
                continue
            ymin, xmin, ymax, xmax = bbox
            pred_anns.append(
                {
                    "image_id": coco_img["id"],
                    "category_id": int(class_id),
                    "bbox": [xmin*org_w, ymin*org_h, (xmax-xmin)*org_w, (ymax-ymin)*org_h],
                    "score": score
                }
            )

        # SHOW Image ground truth and preicted bboxes
        #annIds = coco.getAnnIds(imgIds=coco_img['id'], catIds=catIds, iscrowd=None)
        #anns = coco.loadAnns(annIds)
        #plt.figure(); plt.imshow(org_img); plt.axis('off')
        #draw_bboxes(anns)
        #plt.figure(); plt.imshow(org_img); plt.axis('off')
        #draw_bboxes(pred_anns)
        #break
        for pred in pred_anns:
            final_res.append(pred)

    cocoDt = coco.loadRes(final_res)
    cocoRes = eval_coco(coco, cocoDt, imgIds)
    log_summary(logger, cocoRes.stats)
