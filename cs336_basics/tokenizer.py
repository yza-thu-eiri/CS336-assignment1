import regex as re
import os

def train_bpe_tokenizer(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    special_token_str = "|".join(re.escape(x) for x in special_tokens)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pre_token_counts: dict[str, int] = {}
    vocab_initial_size = 256

    with open(input_path, "r", encoding="utf-8") as f:
        content = f.read()
        minipatches = re.split(special_token_str, content)

        # build pre token table
        for minipath in minipatches:
            pretokens = re.findall(PAT, minipath)
            for pretoken in pretokens:
                if pretoken in pre_token_counts.keys():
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
                if pair in pair_counts.keys():
                    pair_counts[pair] += row_count

                    if row_id in pair_source[pair].keys():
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

            for row_id in list(row_dict.keys()):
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
                    if pair in compare_dict.keys():
                        compare_dict[pair] -= 1
                    else:
                        compare_dict[pair] = -1

                for pair in zip(temp_letters, temp_letters[1:]):
                    if pair in compare_dict.keys():
                        compare_dict[pair] += 1
                    else:
                        compare_dict[pair] = 1

                # 修改pair表
                for pair, times in compare_dict.items():
                    if pair in pair_counts.keys():
                        pair_counts[pair] += times * row_count

                        if pair_counts[pair] == 0:
                            del pair_counts[pair]

                    else:
                        pair_counts[pair] = times * row_count

                    if pair in pair_source.keys():
                        if row_id in pair_source[pair].keys():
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
