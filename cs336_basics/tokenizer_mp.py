import regex as re
import os
from cs336_basics.pretokenization_example import find_chunk_boundaries
from multiprocessing import Pool


def worker(
    input_path: str | os.PathLike,
    start: int,
    end: int,
    special_token_str: str, 
    PAT,
) -> dict[str, int]:
    
    pre_token_counts: dict[str, int] = {}
    b_special_token = special_token_str.encode("utf-8")

    with open(input_path, "rb") as b_f:
        b_f.seek(start)
        b_minipatches = b_f.read(end - start).split(b_special_token)

    # build pre token table
    for b_minipath in b_minipatches:
        minipatch = b_minipath.decode("utf-8")

        pretokens = re.findall(PAT, minipatch)
        for pretoken in pretokens:
            if pretoken in pre_token_counts:
                pre_token_counts[pretoken] += 1
            else:
                pre_token_counts[pretoken] = 1

    return pre_token_counts


def train_bpe_tokenizer(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    special_token_str = special_tokens[0]
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    vocab_initial_size = 256
    num_processes = 16
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            file = f, 
            desired_num_chunks = num_processes, 
            split_special_token = special_token_str.encode("utf-8")
        )

    tasks = list(
        (input_path, *pair, special_token_str, PAT) for pair in zip(boundaries[:-1], boundaries[1:])
        )

    results: list[dict[str, int]]
    with Pool(processes=num_processes) as pool:
        results = pool.starmap(worker, tasks)

    reduced_result: dict[str, int] = {}
    for result_dict in results:
        for word, cnt in result_dict.items():
            if word in reduced_result:
                reduced_result[word] += cnt
            else:
                reduced_result[word] = cnt

    # split word into char
    ptt: list[tuple[tuple[bytes, ...], int]] = []
    for word, cnt in reduced_result.items():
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
