# Model size and speed: final Model C (20261215-1530-modelC-ref-s42)

Validation split, 8,659 images. Latency: median of 50 single-image calls on CPU (Intel(R) Xeon(R) Processor @ 2.30GHz, 2 threads). Written by `python -m src.optimize`.

| Variant | Size (MB) | Size vs Keras | Latency (ms / image) | Speed-up | Val macro-F1 | Val accuracy | Same top-1 as Keras |
|---|---|---|---|---|---|---|---|
| keras_fp32 | 95.1 | 1.00x | 40.9 | 1.00x | 0.9849 | 0.9879 | reference |
| tflite_fp32 | 94.3 | 0.99x | 24.2 | 1.69x | 0.9849 | 0.9879 | 100.00% |
| tflite_fp16 | 47.2 | 0.50x | 26.1 | 1.57x | 0.9851 | 0.9881 | 99.98% |
| tflite_int8 | 24.0 | 0.25x | 5.8 | 7.02x | 0.9856 | 0.9886 | 99.88% |

The int8 file is 4x smaller with no loss of validation macro-F1: it agrees with the Keras model on
99.88% of images. Its 7x speed-up comes from this CPU's int8 instructions (AVX-512 VNNI / AMX); on
a CPU without them the gain is smaller, while the size reduction is the same everywhere. fp16 halves
the size but runs at fp32 speed on CPU, since the weights are expanded back to fp32 at load.
