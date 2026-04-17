#!/usr/bin/env python
# -*- coding: utf-8 -*-

from training.common.evaluation import PolygonIoUEvaluator


class DetectionIoUEvaluator(PolygonIoUEvaluator):
    """Backward-compatible alias over the shared polygon IoU evaluator."""


if __name__ == "__main__":
    evaluator = DetectionIoUEvaluator()
    gts = [[{
        "points": [(0, 0), (1, 0), (1, 1), (0, 1)],
        "text": 1234,
        "ignore": False,
    }, {
        "points": [(2, 2), (3, 2), (3, 3), (2, 3)],
        "text": 5678,
        "ignore": False,
    }]]
    preds = [[{
        "points": [(0.1, 0.1), (1, 0), (1, 1), (0, 1)],
        "text": 123,
        "ignore": False,
    }]]
    results = []
    for gt, pred in zip(gts, preds):
        results.append(evaluator.evaluate_image(gt, pred))
    metrics = evaluator.combine_results(results)
    print(metrics)
