#!/bin/bash

python train.py --num_runs 10 --label_type 'label_diag_superclass' --classes '5'
python train.py --num_runs 10 --label_type 'label_diag_subclass' --classes '23'
python train.py --num_runs 10 --label_type 'label_rhythm' --classes '12'
python train.py --num_runs 10 --label_type 'label_form' --classes '19'
python train.py --num_runs 10 --label_type 'label_all' --classes '71'
python train.py --num_runs 10 --label_type 'label_diag' --classes '44'
python train.py --num_runs 10 --label_type 'label_cpsc' --classes '9'