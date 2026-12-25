"""Configure the CPU runtime before importing TensorFlow."""
import os
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
import tensorflow as tf
