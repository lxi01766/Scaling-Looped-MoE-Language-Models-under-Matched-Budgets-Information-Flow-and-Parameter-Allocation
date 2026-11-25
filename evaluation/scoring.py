"""Official lm-eval TemplateLM tokenization with a native forward callback.

LAMBADA uses full-prefix conditional likelihood, without KV cache or generation.
The complete target word may contain multiple tokens; their log probabilities sum.
"""
import hashlib
import json
import math



class ScoringModel:
    def __init__(self, tokenizer, forward, cache=None, max_length=4096,
                 seed=42):
        self.tokenizer, self.forward, self.responses = tokenizer, forward, cache
        self._max_length, self.seed = max_length,seed
        self.truncations = 0

    @property
    def eot_token_id(self):return self.tokenizer.eos_token_id

    @property
    def max_length(self):return self._max_length

    @property
    def max_gen_toks(self):return 0

    @property
    def tokenizer_name(self):return getattr(self.tokenizer,'name_or_path','openloop-tokenizer')

    def tok_encode(self, string, add_special_tokens=False, **kwargs):
        return self.tokenizer.encode(string,add_special_tokens=bool(add_special_tokens))

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens,skip_special_tokens=False)

    def context_seed(self, context):
        value=json.dumps([self.seed,context],separators=(',',':')).encode()
        return int.from_bytes(hashlib.sha256(value).digest()[:4],'little') % (2**31-1)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        import torch
        maxima={}
        for _,context,continuation in requests:
            key=tuple(context)
            maxima[key]=max(maxima.get(key,0),len(continuation))
        results=[]
        for index,(original,context,continuation) in enumerate(requests):
            if not continuation:
                results.append((0.0,True));continue
            if len(continuation)>self.max_length:
                raise ValueError('Answer exceeds context length; refusing answer truncation')
            full_context=context or [self.eot_token_id]
            budget=self.max_length+1-maxima[tuple(context)]
            cropped=full_context[-max(1,budget):]
            self.truncations += int(len(cropped)<len(full_context))
            key=['loglikelihood',original,cropped,continuation,self.seed]
            cached=self.responses.get(key) if self.responses else None
            if cached is not None:
                results.append((float(cached[0]),bool(cached[1])));continue
            tokens=cropped+continuation
            logits=self.forward(tokens[:-1],self.context_seed(full_context))
            selected=logits[len(cropped)-1:len(tokens)-1].float()
            target=torch.tensor(continuation,device=selected.device,dtype=torch.long)
            scores=torch.log_softmax(selected,dim=-1)
            value=(float(scores.gather(-1,target[:,None]).sum().item()),
                   bool(torch.equal(selected.argmax(-1),target)))
            if not math.isfinite(value[0]):raise FloatingPointError('Nonfinite answer likelihood')
            if self.responses:self.responses.put(key,list(value))
            results.append(value)
            if (index+1)%50==0 or index+1==len(requests):
                print('[EVAL_REQUEST_PROGRESS] '+json.dumps({'kind':'loglikelihood',
                    'done':index+1,'total':len(requests)}),flush=True)
        return results

    def _encode_pair(self, context, continuation):
        end=len(context.rstrip())
        prefix=context[:end]
        tokens=self.tok_encode(context+continuation)
        encoded=self.tok_encode(prefix)
        return encoded,tokens[len(encoded):]

    def loglikelihood(self, requests, disable_tqdm=False):
        # Handle empty continuation before upstream's empty-context token logic.
        encoded=[]
        for request in requests:
            context,continuation=request.args
            if not continuation:
                encoded.append(((context,continuation),self.tok_encode(context),[]));continue
            if context:
                c,t=self._encode_pair(context,continuation)
            else:
                c,t=[self.eot_token_id],self.tok_encode(continuation)
                if t and t[0]==self.eot_token_id:t=t[1:]
            encoded.append(((context,continuation),c,t))
        return self._loglikelihood_tokens(encoded,disable_tqdm)

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError('LAMBADA uses a final-word continuation, not rolling text likelihood')

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError('LAMBADA uses conditional likelihood, not generation')
