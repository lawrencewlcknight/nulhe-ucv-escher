#!/usr/bin/env python3
"""Prepare a fresh 56-hour Wide Precision Batch job; submission is explicit."""
from launch_precision56_batch import build_bundle as _build_bundle, submit as _submit, main as _main


def build_bundle(output, *, run_name):
    return _build_bundle(output, run_name=run_name, network='wide')


def submit(output):
    return _submit(output, network='wide')


if __name__=='__main__':_main(network='wide')
