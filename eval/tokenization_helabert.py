"""HelaBERT tokenizer: exact SentencePiece pieces plus BERT input framing.

BertGenerationTokenizer tokenizes exactly like sp.encode(text, out_type=str) on the HelaBERT SentencePiece model,
which is why the packaged models use it, but it adds no special tokens: tokenizer(a) gives the bare pieces and
tokenizer(a, b) joins the two texts with nothing between them. HelaBERT was pretrained on [CLS] ... [SEP] windows,
so this subclass frames inputs the BERT way:

    single: [CLS] a [SEP]            pair: [CLS] a [SEP] b [SEP]

Segment ids stay 0 everywhere, as in pretraining (single-segment windows, no next-sentence task). The tokenizer does
not return token_type_ids, so the model uses its default zeros.

eval/make_hf_model.py copies this file into each packaged model folder and registers it with AutoTokenizer, so load
the folder with AutoTokenizer.from_pretrained(path, trust_remote_code=True). Without trust_remote_code, loading fails
instead of silently falling back to a tokenizer that adds no [CLS]/[SEP].
"""
from typing import List, Optional

from transformers import BertGenerationTokenizer


class HelaBertTokenizer(BertGenerationTokenizer):
    def build_inputs_with_special_tokens(self, token_ids_0: List[int],
                                         token_ids_1: Optional[List[int]] = None) -> List[int]:
        ids = [self.cls_token_id] + token_ids_0 + [self.sep_token_id]
        return ids if token_ids_1 is None else ids + token_ids_1 + [self.sep_token_id]

    def get_special_tokens_mask(self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None,
                                already_has_special_tokens: bool = False) -> List[int]:
        if already_has_special_tokens:
            return super().get_special_tokens_mask(token_ids_0, token_ids_1, already_has_special_tokens=True)
        mask = [1] + [0] * len(token_ids_0) + [1]
        return mask if token_ids_1 is None else mask + [0] * len(token_ids_1) + [1]

    def create_token_type_ids_from_sequences(self, token_ids_0: List[int],
                                             token_ids_1: Optional[List[int]] = None) -> List[int]:
        return [0] * len(self.build_inputs_with_special_tokens(token_ids_0, token_ids_1))
