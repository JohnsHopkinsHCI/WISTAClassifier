# WISTA model weights

WISTA uses the frozen vision encoder from [SigLIP 2 SO400M/14](https://huggingface.co/google/siglip2-so400m-patch14-384) and adds a trained linear layer with 24 outputs. The checkpoint contains the encoder and the new layer in SafeTensors format. It omits the text encoder. The model weights are distributed under [Apache 2.0](LICENSE.apache-2.0).

The image processor resizes RGB images to 384 × 384 pixels. The output order follows [labels.json](../taxonomy/labels.json). Each score is an independent sigmoid probability. The output labels also include the parent of every predicted leaf. The decision thresholds were calibrated on model-generated training labels before the final refit.
