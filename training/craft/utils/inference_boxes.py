import itertools
import math
import os
import re
import xml.etree.ElementTree as elemTree

import cv2
import numpy as np
import torch

from data import imgproc
from data.dataset import SynthTextDataSet
from training.common.interfaces import ModelBatch
from utils.craft_utils import adjustResultCoordinates, getDetBoxes


# -------------------------------------------------------------------------------------------------------------------#
def rotate_point(xc, yc, xp, yp, theta):
    xoff = xp - xc
    yoff = yp - yc

    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    x_res = cos_theta * xoff + sin_theta * yoff
    y_res = -sin_theta * xoff + cos_theta * yoff
    return int(xc + x_res), int(yc + y_res)


def rotatePoint(xc, yc, xp, yp, theta):
    """Backward-compatible alias for the legacy helper name."""

    return rotate_point(xc, yc, xp, yp, theta)


def add_rotated_shape(cx, cy, w, h, angle):
    p0x, p0y = rotate_point(cx, cy, cx - w / 2, cy - h / 2, -angle)
    p1x, p1y = rotate_point(cx, cy, cx + w / 2, cy - h / 2, -angle)
    p2x, p2y = rotate_point(cx, cy, cx + w / 2, cy + h / 2, -angle)
    p3x, p3y = rotate_point(cx, cy, cx - w / 2, cy + h / 2, -angle)

    points = [[p0x, p0y], [p1x, p1y], [p2x, p2y], [p3x, p3y]]
    return points


def addRotatedShape(cx, cy, w, h, angle):
    """Backward-compatible alias for the legacy helper name."""

    return add_rotated_shape(cx, cy, w, h, angle)


def parse_xml_annotations(xml_path):
    tree = elemTree.parse(xml_path)

    annotations = []
    for element in tree.iter(tag="object"):
        annotation = {}

        annotation["name"] = element.find("name").text

        box_coords = element.iter(tag="robndbox")
        for box_coord in box_coords:
            cx = float(box_coord.find("cx").text)
            cy = float(box_coord.find("cy").text)
            w = float(box_coord.find("w").text)
            h = float(box_coord.find("h").text)
            angle = float(box_coord.find("angle").text)

            annotation["box_coords"] = add_rotated_shape(cx, cy, w, h, angle)
            annotations.append(annotation)

        box_coords = element.iter(tag="bndbox")
        for box_coord in box_coords:
            xmin = int(box_coord.find("xmin").text)
            ymin = int(box_coord.find("ymin").text)
            xmax = int(box_coord.find("xmax").text)
            ymax = int(box_coord.find("ymax").text)

            annotation["box_coords"] = [
                [xmin, ymin],
                [xmax, ymin],
                [xmax, ymax],
                [xmin, ymax],
            ]
            annotations.append(annotation)

    bounds = []
    for annotation in annotations:
        box_info_dict = {"points": None, "text": None, "ignore": None}
        box_info_dict["points"] = np.array(annotation["box_coords"])
        if annotation["name"] == "dnc":
            box_info_dict["text"] = "###"
            box_info_dict["ignore"] = True
        else:
            box_info_dict["text"] = annotation["name"]
            box_info_dict["ignore"] = False
        bounds.append(box_info_dict)

    return bounds


def xml_parsing(xml):
    """Backward-compatible alias for the legacy helper name."""

    return parse_xml_annotations(xml)


# -------------------------------------------------------------------------------------------------------------------#
def load_prescription_gt(data_folder):
    total_img_path = []
    total_imgs_bboxes = []
    for root, directories, files in os.walk(data_folder):
        _ = directories
        for file in files:
            if ".jpg" in file:
                img_path = os.path.join(root, file)
                total_img_path.append(img_path)
            if ".xml" in file:
                gt_path = os.path.join(root, file)
                total_imgs_bboxes.append(gt_path)

    total_imgs_parsing_bboxes = []
    for img_path, bbox in zip(sorted(total_img_path), sorted(total_imgs_bboxes)):
        assert img_path.split(".jpg")[0] == bbox.split(".xml")[0]
        result_label = parse_xml_annotations(bbox)
        total_imgs_parsing_bboxes.append(result_label)
    return total_imgs_parsing_bboxes, sorted(total_img_path)


def load_prescription_ground_truth(data_folder):
    return load_prescription_gt(data_folder)


def load_prescription_cleval_gt(data_folder):
    total_img_path = []
    total_gt_path = []
    for root, directories, files in os.walk(data_folder):
        _ = directories
        for file in files:
            if ".jpg" in file:
                img_path = os.path.join(root, file)
                total_img_path.append(img_path)
            if "_cl.txt" in file:
                gt_path = os.path.join(root, file)
                total_gt_path.append(gt_path)

    total_imgs_parsing_bboxes = []
    for img_path, gt_path in zip(sorted(total_img_path), sorted(total_gt_path)):
        assert img_path.split(".jpg")[0] == gt_path.split("_label_cl.txt")[0]

        lines = open(gt_path, encoding="utf-8").readlines()
        word_bboxes = []

        for line in lines:
            box_info_dict = {"points": None, "text": None, "ignore": None}
            box_info = line.strip().encode("utf-8").decode("utf-8-sig").split(",")

            box_points = [int(box_info[i]) for i in range(8)]
            box_info_dict["points"] = np.array(box_points)
            word_bboxes.append(box_info_dict)
        total_imgs_parsing_bboxes.append(word_bboxes)

    return total_imgs_parsing_bboxes, sorted(total_img_path)


def load_synthtext_gt(data_folder):

    synth_dataset = SynthTextDataSet(
        output_size=768, data_dir=data_folder, saved_gt_dir=data_folder, logging=False
    )
    img_names, img_bbox, img_words = synth_dataset.load_data(bbox="word")

    total_img_path = []
    total_imgs_bboxes = []
    for index in range(len(img_bbox[:100])):
        img_path = os.path.join(data_folder, img_names[index][0])
        total_img_path.append(img_path)
        try:
            wordbox = img_bbox[index].transpose((2, 1, 0))
        except:
            wordbox = np.expand_dims(img_bbox[index], axis=0)
            wordbox = wordbox.transpose((0, 2, 1))

        words = [re.split(" \n|\n |\n| ", t.strip()) for t in img_words[index]]
        words = list(itertools.chain(*words))
        words = [t for t in words if len(t) > 0]

        if len(words) != len(wordbox):
            usable_count = min(len(words), len(wordbox))
            words = words[:usable_count]
            wordbox = wordbox[:usable_count]

        single_img_bboxes = []
        for j in range(len(words)):
            box_info_dict = {"points": None, "text": None, "ignore": None}
            box_info_dict["points"] = wordbox[j]
            box_info_dict["text"] = words[j]
            box_info_dict["ignore"] = False
            single_img_bboxes.append(box_info_dict)

        total_imgs_bboxes.append(single_img_bboxes)

    return total_imgs_bboxes, total_img_path


def load_icdar2015_gt(data_folder, is_training=False):
    if is_training:
        image_folder_name = "ch4_training_images"
        gt_folder_name = "ch4_training_localization_transcription_gt"
    else:
        image_folder_name = "ch4_test_images"
        gt_folder_name = "ch4_test_localization_transcription_gt"

    gt_folder_path = os.listdir(os.path.join(data_folder, gt_folder_name))
    total_imgs_bboxes = []
    total_img_path = []
    for gt_path in gt_folder_path:
        gt_path = os.path.join(os.path.join(data_folder, gt_folder_name), gt_path)
        img_path = (
            gt_path.replace(gt_folder_name, image_folder_name)
            .replace(".txt", ".jpg")
            .replace("gt_", "")
        )
        image = cv2.imread(img_path)
        lines = open(gt_path, encoding="utf-8").readlines()
        single_img_bboxes = []
        for line in lines:
            box_info_dict = {"points": None, "text": None, "ignore": None}

            box_info = line.strip().encode("utf-8").decode("utf-8-sig").split(",")
            box_points = [int(box_info[j]) for j in range(8)]
            word = box_info[8:]
            word = ",".join(word)
            box_points = np.array(box_points, np.int32).reshape(4, 2)
            cv2.polylines(
                image, [np.array(box_points).astype(np.int_)], True, (0, 0, 255), 1
            )
            box_info_dict["points"] = box_points
            box_info_dict["text"] = word
            box_info_dict["ignore"] = word == "###"
            single_img_bboxes.append(box_info_dict)
        total_imgs_bboxes.append(single_img_bboxes)
        total_img_path.append(img_path)
    return total_imgs_bboxes, total_img_path


def load_icdar2015_ground_truth(data_folder, is_training=False):
    return load_icdar2015_gt(data_folder, is_training=is_training)


def load_icdar2013_gt(data_folder, is_training=False):
    if is_training:
        image_folder_name = "Challenge2_Test_Task12_Images"
        gt_folder_name = "Challenge2_Test_Task1_GT"
    else:
        image_folder_name = "Challenge2_Test_Task12_Images"
        gt_folder_name = "Challenge2_Test_Task1_GT"

    gt_folder_path = os.listdir(os.path.join(data_folder, gt_folder_name))

    total_imgs_bboxes = []
    total_img_path = []
    for gt_path in gt_folder_path:
        gt_path = os.path.join(os.path.join(data_folder, gt_folder_name), gt_path)
        img_path = (
            gt_path.replace(gt_folder_name, image_folder_name)
            .replace(".txt", ".jpg")
            .replace("gt_", "")
        )
        image = cv2.imread(img_path)
        lines = open(gt_path, encoding="utf-8").readlines()
        single_img_bboxes = []
        for line in lines:
            box_info_dict = {"points": None, "text": None, "ignore": None}

            box_info = line.strip().encode("utf-8").decode("utf-8-sig").split(",")
            box = [int(box_info[j]) for j in range(4)]
            word = box_info[4:]
            word = ",".join(word)
            box = [
                [box[0], box[1]],
                [box[2], box[1]],
                [box[2], box[3]],
                [box[0], box[3]],
            ]

            box_info_dict["points"] = box
            box_info_dict["text"] = word
            box_info_dict["ignore"] = word == "###"
            single_img_bboxes.append(box_info_dict)

        total_imgs_bboxes.append(single_img_bboxes)
        total_img_path.append(img_path)

    return total_imgs_bboxes, total_img_path


def load_icdar2013_ground_truth(data_folder, is_training=False):
    return load_icdar2013_gt(data_folder, is_training=is_training)


def test_net(
    net,
    image,
    text_threshold,
    link_threshold,
    low_text,
    cuda,
    poly,
    canvas_size=1280,
    mag_ratio=1.5,
):
    # resize

    img_resized, target_ratio, size_heatmap = imgproc.resize_aspect_ratio(
        image, canvas_size, interpolation=cv2.INTER_LINEAR, mag_ratio=mag_ratio
    )
    ratio_h = ratio_w = 1 / target_ratio

    # preprocessing
    x = imgproc.normalizeMeanVariance(img_resized)
    x = torch.from_numpy(x).permute(2, 0, 1)  # [h, w, c] to [c, h, w]
    x = Variable(x.unsqueeze(0))  # [c, h, w] to [b, c, h, w]
    if cuda:
        x = x.cuda()

    # forward pass
    with torch.no_grad():
        y, feature = net(x)

    # make score and link map
    score_text = y[0, :, :, 0].cpu().data.numpy().astype(np.float32)
    score_link = y[0, :, :, 1].cpu().data.numpy().astype(np.float32)

    # NOTE
    score_text = score_text[: size_heatmap[0], : size_heatmap[1]]
    score_link = score_link[: size_heatmap[0], : size_heatmap[1]]

    # Post-processing
    boxes, polys = getDetBoxes(
        score_text, score_link, text_threshold, link_threshold, low_text, poly
    )

    # coordinate adjustment
    boxes = adjustResultCoordinates(boxes, ratio_w, ratio_h)
    polys = adjustResultCoordinates(polys, ratio_w, ratio_h)
    for k in range(len(polys)):
        if polys[k] is None:
            polys[k] = boxes[k]

    # render results (optional)
    score_text = score_text.copy()
    render_score_text = imgproc.cvt2HeatmapImg(score_text)
    render_score_link = imgproc.cvt2HeatmapImg(score_link)
    render_img = [render_score_text, render_score_link]
    # ret_score_text = imgproc.cvt2HeatmapImg(render_img)

    return boxes, polys, render_img


def test_detector_model(
    model,
    image,
    cuda,
    canvas_size=1280,
    mag_ratio=1.5,
):
    device = "cuda" if cuda else None
    predictions, outputs, image_info = model.predict_image_word_boxes(
        image,
        device=device,
        canvas_size=canvas_size,
        mag_ratio=mag_ratio,
    )
    char_heatmap = (
        model.get_char_heatmap(outputs)[0, 0].detach().cpu().numpy().astype(np.float32)
    )
    affinity_heatmap = (
        model.get_affinity_heatmap(outputs)[0, 0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    char_heatmap = char_heatmap[: image_info.heatmap_height, : image_info.heatmap_width]
    affinity_heatmap = affinity_heatmap[
        : image_info.heatmap_height, : image_info.heatmap_width
    ]
    boxes = [np.asarray(pred.box) for pred in predictions]
    polys = [np.asarray(pred.box) for pred in predictions]
    for k in range(len(polys)):
        if polys[k] is None:
            polys[k] = boxes[k]

    render_score_text = imgproc.cvt2HeatmapImg(char_heatmap.copy())
    render_score_link = imgproc.cvt2HeatmapImg(affinity_heatmap.copy())
    render_img = [render_score_text, render_score_link]
    return boxes, polys, render_img
