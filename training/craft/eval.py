# -*- coding: utf-8 -*-

import argparse
import os
from typing import Any

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import wandb
from config.load_config import ConfigNode, load_config
from craftlab.models import CraftBaseModel
from tqdm import tqdm
from utils.inference_boxes import (
    load_icdar2013_gt,
    load_icdar2015_gt,
    load_synthtext_gt,
)

from training.common import (
    PolygonIoUEvaluator,
    evaluate_samples,
    load_eval_samples,
    load_model_for_eval,
)


def _apply_craft_eval_postprocess(
    model: Any,
    config: ConfigNode,
) -> None:
    current = getattr(model, "postprocess_config", None)
    if current is None:
        return
    output_stride = int(getattr(current, "output_stride", 2))
    model.postprocess_config = type(current)(
        text_threshold=float(config.text_threshold),
        link_threshold=float(config.link_threshold),
        low_text=float(config.low_text),
        poly=bool(config.poly),
        output_stride=output_stride,
    )


def save_result_synth(img_file, img, pre_output, pre_box, gt_box=None, result_dir=""):

    img = np.array(img)
    img_copy = img.copy()
    region = pre_output[0]
    affinity = pre_output[1]

    # make result file list
    filename, file_ext = os.path.splitext(os.path.basename(img_file))

    # draw bounding boxes for prediction, color green
    for i, box in enumerate(pre_box):
        poly = np.array(box).astype(np.int32).reshape((-1))
        poly = poly.reshape(-1, 2)
        try:
            cv2.polylines(
                img, [poly.reshape((-1, 1, 2))], True, color=(0, 255, 0), thickness=2
            )
        except:
            pass

    # draw bounding boxes for gt, color red
    if gt_box is not None:
        for j in range(len(gt_box)):
            cv2.polylines(
                img,
                [np.array(gt_box[j]["points"]).astype(np.int32).reshape((-1, 1, 2))],
                True,
                color=(0, 0, 255),
                thickness=2,
            )

    # draw overlay image
    overlay_img = overlay(img_copy, region, affinity, pre_box)

    # Save result image
    res_img_path = result_dir + "/res_" + filename + ".jpg"
    cv2.imwrite(res_img_path, img)

    overlay_image_path = result_dir + "/res_" + filename + "_box.jpg"
    cv2.imwrite(overlay_image_path, overlay_img)


def save_result_2015(img_file, img, pre_output, pre_box, gt_box, result_dir):

    img = np.array(img)
    img_copy = img.copy()
    region = pre_output[0]
    affinity = pre_output[1]

    # make result file list
    filename, file_ext = os.path.splitext(os.path.basename(img_file))

    for i, box in enumerate(pre_box):
        poly = np.array(box).astype(np.int32).reshape((-1))
        poly = poly.reshape(-1, 2)
        try:
            cv2.polylines(
                img, [poly.reshape((-1, 1, 2))], True, color=(0, 255, 0), thickness=2
            )
        except:
            pass

    if gt_box is not None:
        for j in range(len(gt_box)):
            _gt_box = np.array(gt_box[j]["points"]).reshape(-1, 2).astype(np.int32)
            if gt_box[j]["text"] == "###":
                cv2.polylines(img, [_gt_box], True, color=(128, 128, 128), thickness=2)
            else:
                cv2.polylines(img, [_gt_box], True, color=(0, 0, 255), thickness=2)

    # draw overlay image
    overlay_img = overlay(img_copy, region, affinity, pre_box)

    # Save result image
    res_img_path = result_dir + "/res_" + filename + ".jpg"
    cv2.imwrite(res_img_path, img)

    overlay_image_path = result_dir + "/res_" + filename + "_box.jpg"
    cv2.imwrite(overlay_image_path, overlay_img)


def save_result_2013(img_file, img, pre_output, pre_box, gt_box=None, result_dir=""):

    img = np.array(img)
    img_copy = img.copy()
    region = pre_output[0]
    affinity = pre_output[1]

    # make result file list
    filename, file_ext = os.path.splitext(os.path.basename(img_file))

    # draw bounding boxes for prediction, color green
    for i, box in enumerate(pre_box):
        poly = np.array(box).astype(np.int32).reshape((-1))
        poly = poly.reshape(-1, 2)
        try:
            cv2.polylines(
                img, [poly.reshape((-1, 1, 2))], True, color=(0, 255, 0), thickness=2
            )
        except:
            pass

    # draw bounding boxes for gt, color red
    if gt_box is not None:
        for j in range(len(gt_box)):
            cv2.polylines(
                img,
                [np.array(gt_box[j]["points"]).reshape((-1, 1, 2))],
                True,
                color=(0, 0, 255),
                thickness=2,
            )

    # draw overlay image
    overlay_img = overlay(img_copy, region, affinity, pre_box)

    # Save result image
    res_img_path = result_dir + "/res_" + filename + ".jpg"
    cv2.imwrite(res_img_path, img)

    overlay_image_path = result_dir + "/res_" + filename + "_box.jpg"
    cv2.imwrite(overlay_image_path, overlay_img)


def overlay(image, region, affinity, single_img_bbox):

    height, width, channel = image.shape

    region_score = cv2.resize(region, (width, height))
    affinity_score = cv2.resize(affinity, (width, height))

    overlay_region = cv2.addWeighted(image.copy(), 0.4, region_score, 0.6, 5)
    overlay_aff = cv2.addWeighted(image.copy(), 0.4, affinity_score, 0.6, 5)

    boxed_img = image.copy()
    for word_box in single_img_bbox:
        cv2.polylines(
            boxed_img,
            [word_box.astype(np.int32).reshape((-1, 1, 2))],
            True,
            color=(0, 255, 0),
            thickness=3,
        )

    temp1 = np.hstack([image, boxed_img])
    temp2 = np.hstack([overlay_region, overlay_aff])
    temp3 = np.vstack([temp1, temp2])

    return temp3


def load_test_dataset_iou(test_folder_name, config):
    dataset_loaders = {
        "synthtext": lambda: load_synthtext_gt(config.test_data_dir),
        "icdar2013": lambda: load_icdar2013_gt(data_folder=config.test_data_dir),
        "icdar2015": lambda: load_icdar2015_gt(data_folder=config.test_data_dir),
        "custom_data": lambda: load_icdar2015_gt(data_folder=config.test_data_dir),
    }
    try:
        loader = dataset_loaders[test_folder_name]
    except KeyError:
        print("not found test dataset")
        return None, None
    return loader()


def viz_test(img, pre_output, pre_box, gt_box, img_name, result_dir, test_folder_name):

    if test_folder_name == "synthtext":
        save_result_synth(
            img_name, img[:, :, ::-1].copy(), pre_output, pre_box, gt_box, result_dir
        )
    elif test_folder_name == "icdar2013":
        save_result_2013(
            img_name, img[:, :, ::-1].copy(), pre_output, pre_box, gt_box, result_dir
        )
    elif test_folder_name == "icdar2015":
        save_result_2015(
            img_name, img[:, :, ::-1].copy(), pre_output, pre_box, gt_box, result_dir
        )
    elif test_folder_name == "custom_data":
        save_result_2015(
            img_name, img[:, :, ::-1].copy(), pre_output, pre_box, gt_box, result_dir
        )
    else:
        print("not found test dataset")


def main_eval(model_path, backbone, config, evaluator, result_dir, buffer, model, mode):
    if not os.path.exists(result_dir):
        os.makedirs(result_dir, exist_ok=True)

    dataset_name = getattr(config, "dataset_name", "custom_data")

    if mode == "weak_supervision" and torch.cuda.device_count() != 1:
        gpu_count = torch.cuda.device_count() // 2
    else:
        gpu_count = torch.cuda.device_count()
    gpu_idx = torch.cuda.current_device()
    torch.cuda.set_device(gpu_idx)
    inference_model = model

    if model is None:
        piece_samples = load_eval_samples(
            dataset_name,
            root=config.test_data_dir,
            split="test",
        )
        print("Loading weights from checkpoint (" + model_path + ")")
        inference_model = load_model_for_eval(
            "craft_base",
            config=config,
            checkpoint_path=model_path,
            map_location=f"cuda:{gpu_idx}" if config.cuda else "cpu",
            strict=True,
        )
        if config.cuda:
            inference_model = inference_model.cuda()
            cudnn.benchmark = False

    else:
        is_craft_base_model = (
            getattr(model, "model_name", None) == "craft_base"
            and hasattr(model, "postprocess_config")
        )
        if (
            backbone == "vgg"
            and not is_craft_base_model
            and not isinstance(model, CraftBaseModel)
        ):
            inference_model = CraftBaseModel(pretrained=False, net=model)
        if buffer is not None:
            assert all(
                v is None for v in buffer
            ), "Buffer already filled with another value."
        total_samples = load_eval_samples(
            dataset_name,
            root=config.test_data_dir,
            split="test",
        )
        slice_idx = len(total_samples) // gpu_count

        if gpu_idx == gpu_count - 1:
            piece_samples = total_samples[gpu_idx * slice_idx :]
        else:
            piece_samples = total_samples[
                gpu_idx * slice_idx : (gpu_idx + 1) * slice_idx
            ]

    if (
        getattr(inference_model, "model_name", None) == "craft_base"
        and hasattr(inference_model, "postprocess_config")
    ):
        _apply_craft_eval_postprocess(inference_model, config)

    inference_model.eval()
    device = f"cuda:{gpu_idx}" if config.cuda else "cpu"
    metrics = evaluate_samples(
        inference_model,
        piece_samples,
        device=device,
        canvas_size=config.canvas_size,
        mag_ratio=config.mag_ratio,
        evaluator=evaluator,
    )
    print(metrics)
    return metrics


def cal_eval(config, data, res_dir_name, opt, mode):
    evaluator = PolygonIoUEvaluator()
    test_config = ConfigNode(config.test[data])
    res_dir = os.path.join("exp", args.yaml, f"{res_dir_name}")

    if opt == "iou_eval":
        main_eval(
            config.test.trained_model,
            config.train.backbone,
            test_config,
            evaluator,
            res_dir,
            buffer=None,
            model=None,
            mode=mode,
        )
    else:
        print("Undefined evaluation")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="CRAFT Text Detection Eval")
    parser.add_argument(
        "--yaml",
        "--yaml_file_name",
        default="custom_data_train",
        type=str,
        help="Load configuration",
    )
    args = parser.parse_args()

    # load configure
    config = load_config(args.yaml)
    config = ConfigNode(config)

    if config["wandb_opt"]:
        wandb.init(project="evaluation", entity="gmuffiness", name=args.yaml)
        wandb.config.update(config)

    val_result_dir_name = args.yaml
    cal_eval(
        config,
        "custom_data",
        val_result_dir_name + "-ic15-iou",
        opt="iou_eval",
        mode=None,
    )
