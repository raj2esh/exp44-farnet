"""Metric job (heavy imports inside the worker: fork-safe). Uses the verified WSCOD metric code."""


def job(fname, gt, probs):
    import sys
    sys.path.insert(0, '/scratch/t25089/RJ/SAM-RNet-exp42-amsp/analysis/phaseB0')
    from b0_common import metric_job
    return metric_job(fname, gt, probs)
