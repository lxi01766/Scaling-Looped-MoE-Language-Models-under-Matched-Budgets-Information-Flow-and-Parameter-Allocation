"""Use the pinned harness tokenization contract over the independent scoring core."""
from lm_eval.api.model import TemplateLM
from evaluation.scoring import ScoringModel


class OpenLoopLM(ScoringModel,TemplateLM):
    def __init__(self,*args,**kwargs):
        TemplateLM.__init__(self)
        ScoringModel.__init__(self,*args,**kwargs)

    def _encode_pair(self,context,continuation):
        return TemplateLM._encode_pair(self,context,continuation)
