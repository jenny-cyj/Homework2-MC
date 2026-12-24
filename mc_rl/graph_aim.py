"""T4C: single-stream CUDA Graph inference with optional close-range updates."""
import copy
from functools import partial

import torch

from mc_rl.visual_tracking import MaskAim, MaskStream, network


class Graph:
    """Single stream and fixed shapes. Caller consumes outputs before next replay."""
    def __init__(self, fn, sample):
        self.fn = fn  # Captured pointers require the original weights to remain alive.
        self.input = sample.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                fn(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.output = fn(self.input)

    def __call__(self,x):
        if x.shape!=self.input.shape or x.dtype!=self.input.dtype:
            raise ValueError('Unexpected graph input')
        self.input.copy_(x)
        self.graph.replay()
        return self.output


class GraphAim(MaskAim):
    def __init__(self,trunk,prey,*,single=False):
        super().__init__(trunk,prey)
        self.single = single
        # Own our captured function. The eager SAM network is shared read-only.
        model = copy.copy(network())
        detector = self.prey.detector.detector
        with torch.inference_mode():
            sample = torch.zeros((1,3,512,512),device='cuda')
            detector.model = Graph(detector.model,sample)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                model.forward_image = Graph(model.forward_image,sample)
        self.prey.stream_type = partial(MaskStream,model)

    def pursuit_step(self,box):
        if self.single and box is not None and max(box[2:4])>=.14:
            return 1
        return super().pursuit_step(box)
