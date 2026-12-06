import regex as re
import os
import pickle
from collections.abc import Iterable, Iterator

def train_bpe_tokenizer(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    special_token_str = "|".join(re.escape(x) for x in special_tokens)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pattern = re.compile(PAT)
    pre_token_counts: dict[str, int] = {}
    vocab_initial_size = 256

    with open(input_path, "r", encoding="utf-8") as f:
        content = f.read()
        minipatches = re.split(special_token_str, content)

        # build pre token table
        for minipath in minipatches:
            pretokens = re.findall(PAT, minipath)
            for pretoken in pretokens:
                if pretoken in pre_token_counts:
                    pre_token_counts[pretoken] += 1
                else:
                    pre_token_counts[pretoken] = 1

        # split word into char
        ptt: list[tuple[tuple[bytes, ...], int]] = []
        for word, cnt in pre_token_counts.items():
            bword = word.encode("utf-8")
            bletters = tuple(bytes([x]) for x in bword)
            ptt.append(
                (bletters, cnt)
            )

        # pair_counts[pair] -> dist[pair] -> global count
        pair_counts: dict[tuple[bytes, bytes], int] = {}

        # pair_source[pair] -> dist[row_id] -> row appearence count
        pair_source: dict[tuple[bytes, bytes], dict[int, int]] = {}

        # initial vocab
        vocab = {}
        for i in range(vocab_initial_size):
            vocab[i] = bytes([i])

        # build vocab from ptt
        for i in range(len(ptt)):
            row_id = i
            letters, row_count = ptt[i]
            for pair in zip(letters, letters[1:]):
                if pair in pair_counts:
                    pair_counts[pair] += row_count

                    if row_id in pair_source[pair]:
                        pair_source[pair][row_id] += 1
                    else:
                        pair_source[pair][row_id] = 1
                    
                else:
                    pair_counts[pair] = row_count
                    pair_source[pair] = {}
                    pair_source[pair][row_id] = 1

        vocab_id = vocab_initial_size - 1
        for token in special_tokens:
            vocab_id += 1
            vocab[vocab_id] = token.encode("utf-8")
            
        merges = []
        while len(vocab) < vocab_size and len(pair_counts) > 0:
            merge_pair = max(pair_counts, key=lambda x: (pair_counts[x], x))
            row_dict = pair_source[merge_pair]

            vocab_id += 1
            vocab[vocab_id] = merge_pair[0] + merge_pair[1]
            merges.append(merge_pair)

            for row_id in list(row_dict):
                row_apperance_cnt = row_dict[row_id]
                letters, row_count = ptt[row_id]

                # 计算新的letter表
                temp_letters = []
                i = 0
                while i < len(letters):
                    # 最后一个token单独处理
                    if i == len(letters) - 1:
                        temp_letters.append(letters[i])
                        i += 1
                    else:
                        pair = (letters[i], letters[i+1])
                        # 不匹配就pass
                        if pair != merge_pair:
                            temp_letters.append(letters[i])
                            i += 1
                        else:
                            # 匹配则开始合并
                            temp_letters.append(letters[i] + letters[i+1])
                            i += 2

                # 对比新旧letter表的增减
                compare_dict = {}
                for pair in zip(letters, letters[1:]):
                    if pair in compare_dict:
                        compare_dict[pair] -= 1
                    else:
                        compare_dict[pair] = -1

                for pair in zip(temp_letters, temp_letters[1:]):
                    if pair in compare_dict:
                        compare_dict[pair] += 1
                    else:
                        compare_dict[pair] = 1

                # 修改pair表
                for pair, times in compare_dict.items():
                    if pair in pair_counts:
                        pair_counts[pair] += times * row_count

                        if pair_counts[pair] == 0:
                            del pair_counts[pair]

                    else:
                        pair_counts[pair] = times * row_count

                    if pair in pair_source:
                        if row_id in pair_source[pair]:
                            pair_source[pair][row_id] += times

                            if pair_source[pair][row_id] == 0:
                                del pair_source[pair][row_id]

                            if pair_source[pair] == {}:
                                del pair_source[pair]
            
                        else:
                            pair_source[pair][row_id] = times

                        
                    else:
                        pair_source[pair] = {}
                        pair_source[pair][row_id] = times

                ptt[row_id] = (tuple(temp_letters), row_count)

    return vocab, merges


# AI-assisted learning reference; not an independently completed assignment.
class Tokenizer:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = dict(vocab)
        self.merges = merges
        self.special_tokens = special_tokens or []
        vocab_id = max(self.vocab, default=-1) + 1
        for token in self.special_tokens:
            b_token = token.encode("utf-8")
            if b_token not in self.vocab.values():
                self.vocab[vocab_id] = b_token
                vocab_id += 1
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        self.merge_rank = {pair: rank for rank, pair in enumerate(self.merges)}

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    def _split_special_tokens(self, text):
        if not self.special_tokens:
            return [text]
        tokens = sorted(self.special_tokens, key=len, reverse=True)
        escaped_tokens = [re.escape(x) for x in tokens]
        pattern = "(" + "|".join(escaped_tokens) + ")"
        return re.split(pattern, text)

    def _pretokenize(self, chunk):
        return re.findall(self.PAT, chunk)

    def _get_merge_candidates(self, b_letters):
        temp_dist = {}
        for pair in zip(b_letters, b_letters[1:]):
            if pair in self.merge_rank:
                temp_dist[pair] = self.merge_rank[pair]
        return temp_dist

    @staticmethod
    def _merge_pair(b_letters, merge_pair):
        temp_letters = []
        i = 0
        while i < len(b_letters):
            if (i + 1 < len(b_letters)
                    and (b_letters[i], b_letters[i + 1]) == merge_pair):
                temp_letters.append(b_letters[i] + b_letters[i + 1])
                i += 2
            else:
                temp_letters.append(b_letters[i])
                i += 1
        return tuple(temp_letters)

    def _encode_pretoken(self, pretoken):
        b_letters = tuple(bytes([x]) for x in pretoken.encode("utf-8"))
        while True:
            temp_dist = self._get_merge_candidates(b_letters)
            if not temp_dist:
                break
            merge_pair = min(temp_dist, key=temp_dist.get)
            b_letters = self._merge_pair(b_letters, merge_pair)
        return [self.reverse_vocab[letter] for letter in b_letters]

    def encode(self, text: str) -> list[int]:
        result = []
        for chunk in self._split_special_tokens(text):
            if chunk in self.special_tokens:
                result.append(self.reverse_vocab[chunk.encode("utf-8")])
            else:
                for pretoken in self._pretokenize(chunk):
                    result.extend(self._encode_pretoken(pretoken))
        return result

    def decode(self, ids: list[int]) -> str:
        byte_list = [self.vocab[token_id] for token_id in ids]
        byte_string = b"".join(byte_list)
        return byte_string.decode("utf-8", errors="replace")

    def _find_stream_cut(self, text):
        max_special_len = max(map(len, self.special_tokens), default=0)
        safe_end = len(text) - max_special_len
        cut = 0
        offset = 0
        for chunk in self._split_special_tokens(text):
            if chunk in self.special_tokens:
                end = offset + len(chunk)
                if end <= safe_end:
                    cut = end
            else:
                for match in re.finditer(r"\s+", chunk):
                    pos = offset + match.start()
                    if pos <= safe_end:
                        cut = max(cut, pos)
            offset += len(chunk)
        return cut

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        pending = ""
        for chunk in iterable:
            pending += chunk
            cut = self._find_stream_cut(pending)
            if cut:
                yield from self.encode(pending[:cut])
                pending = pending[cut:]
        if pending:
            yield from self.encode(pending)
