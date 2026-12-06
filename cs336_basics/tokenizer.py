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


# Based on the learner's implementation; AI-assisted completion and function extraction.
class Tokenizer:

    def __init__(self, vocab, merges, special_tokens=None):
        # vocab: dict[int, bytes]
        # merges: list[tuple[bytes, bytes]]
        # special_tokens: list[str] | None = None

        self.vocab = vocab
        self.merges = merges
        self.merge_set = set(merges)
        self.special_tokens = special_tokens
        self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        vocab_length = len(self.vocab)

        vocab_id = vocab_length
        if special_tokens:
            for special_token in self.special_tokens:
                b_special = special_token.encode("utf-8")
                if b_special not in self.vocab.values():
                    self.vocab[vocab_id] = b_special
                    vocab_id += 1

        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        # vocab_filepath: str
        # merges_filepath: str
        # special_tokens: list[str] | None = None
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    def _split_special_tokens(self, text):
        if self.special_tokens:
            # 重叠的 Special Tokens 优先匹配长字符串
            special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            # 正则化
            escaped_special_tokens = [re.escape(x) for x in special_tokens]
            # 组装 |
            escaped_pattern = "|".join(escaped_special_tokens)
            # 增加捕获符号
            pattern = "(" + escaped_pattern + ")"

            chunk_list = re.split(pattern, text)
        else:
            chunk_list = [text]

        return chunk_list

    def _pretokenize(self, chunk):
        return re.findall(self.PAT, chunk)

    def _get_merge_candidates(self, b_letters):
        temp_dist = {}

        for pair in zip(b_letters[:-1], b_letters[1:]):
            if pair in self.merge_set:
                # 沿用学习者的 Token ID 优先级：
                # 自训词表及已核验 GPT-2 fixture 的 ID 顺序与 Merge Rank 一致。
                temp_dist[pair] = self.reverse_vocab[pair[0]+pair[1]]

        return temp_dist

    @staticmethod
    def _merge_pair(b_letters, merge_pair):
        # 计算新的letter表（沿用 Training 中的扫描逻辑）
        temp_letters = []
        i = 0
        while i < len(b_letters):
            # 最后一个token单独处理
            if i == len(b_letters) - 1:
                temp_letters.append(b_letters[i])
                i += 1
            else:
                pair = (b_letters[i], b_letters[i+1])
                # 不匹配就pass
                if pair != merge_pair:
                    temp_letters.append(b_letters[i])
                    i += 1
                else:
                    # 匹配则开始合并
                    temp_letters.append(b_letters[i] + b_letters[i+1])
                    i += 2

        return tuple(temp_letters)

    def _encode_pretoken(self, pretoken):
        b_letters = tuple(bytes([x]) for x in pretoken.encode("utf-8"))

        while True:
            temp_dist = self._get_merge_candidates(b_letters)

            if not temp_dist:
                break

            merge_pair = min(temp_dist, key=lambda x: (temp_dist[x], x))
            b_letters = self._merge_pair(b_letters, merge_pair)

        result = []
        for letter in b_letters:
            result.append(self.reverse_vocab[letter])

        return result

    def encode(self, text: str) -> list[int]:
        chunk_list = self._split_special_tokens(text)
        result = []

        for chunk in chunk_list:

            if self.special_tokens and chunk in self.special_tokens:
                result.append(
                    self.reverse_vocab[chunk.encode("utf-8")]
                )

            else:
                pretoken_list = self._pretokenize(chunk)

                for pretoken in pretoken_list:
                    result.extend(self._encode_pretoken(pretoken))

        return result

    def decode(self, ids: list[int]) -> str:
        byte_list = [self.vocab[token_id] for token_id in ids]
        byte_string = b"".join(byte_list)
        text = byte_string.decode("utf-8", errors="replace")
        return text

    def _find_stream_cut(self, text):
        max_special_len = max(map(len, self.special_tokens or []), default=0)
        safe_end = len(text) - max_special_len
        end = len(text)

        for chunk in reversed(self._split_special_tokens(text)):
            offset = end - len(chunk)

            if self.special_tokens and chunk in self.special_tokens:
                # Special Token 的结束位置
                if end <= safe_end:
                    return end
            else:
                # 从后向前寻找连续空白序列的起点
                for match in re.finditer(r"(?r)\s+", chunk):
                    pos = offset + match.start()
                    if pos <= safe_end:
                        return pos

            end = offset

        return 0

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
