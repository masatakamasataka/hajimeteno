#!/usr/bin/python3

import os
import sys
import numpy as np
from numba import njit, prange, uint32, uint64
import heapq
from threading import Timer
from collections import defaultdict
import time

stime = time.time()
#-----------------------------------
# グローバル
#-----------------------------------
gNNN = 1001
gPATH = ''
only_flag = 0
OM = -1
baibai_flag = 0

#-----------------------------------
# タイムアウト設定
#-----------------------------------
timeout = False
def timeout_handler():
    global gNNN, gPATH
    print(gNNN, flush=True)
    print(gPATH, flush=True)
    os._exit(0)

#ti = Timer(13.6, timeout_handler)
ti = Timer(11113.6, timeout_handler)
ti.daemon = True
ti.start()

#-----------------------------------
# 標準入力読み込み
#-----------------------------------
lines = [line.strip() for line in sys.stdin if line.strip()]
N = int(lines[0])
direction_map = {'R': 1, 'L': -1, '.': 0}

ma_org = np.array([[direction_map[char] for char in line] for line in lines[1:N+1]], dtype=np.int8)
da_org_rows = [[int(char) for char in line] for line in lines[N+1:N*2+1]]

# Pad da_org if its dimensions are smaller than ma_org
if len(da_org_rows) < N:
    padding = [[0] * N for _ in range(N - len(da_org_rows))]
    da_org_rows.extend(padding)

da_org = np.array(da_org_rows, dtype=np.int8)

# ravelでフラット化 (１次元化)
mda_org = (ma_org * da_org).astype(np.int32).ravel()
da_org2 = da_org.ravel()

def mark_grid_mirrors_strict(ma):
    N = ma.shape[0]
    is_grid = np.zeros_like(ma, dtype=bool)

    for r in range(N - 1):
        for c in range(N - 1):
            block = ma[r:r+2, c:c+2]
            if np.array_equal(block, np.array([[-1, 1],
                                               [ 1,-1]])):
                # ブロック全てを True に設定
                is_grid[r:r+2, c:c+2] = True

    return is_grid

is_grid = mark_grid_mirrors_strict(ma_org)
grid_only = not np.any((ma_org != 0) & (~is_grid))

full_grid = np.all(is_grid) and np.any(is_grid)

nonzero = ma_org[ma_org != 0]
same_direction = nonzero.size > 0 and np.all(nonzero == nonzero[0])

if grid_only:
    print("★格子だけの問題！！")
else:
    print("★格子だけじゃない")

if full_grid:
    print("★フルグリッド!!!")
else:
    print("★だけどフルじゃない!")

if same_direction:
    print("同一方向ミラーのみ")
else:
    print("LR混在")


# N が大きいときだけ

THRESHOLD9 = 8
#THRESHOLD9 = 9999

if N > THRESHOLD9:
    print('bobo')
    # counts に 0～9がいくつあるか入ってる。
    counts = np.bincount(da_org2, minlength=10)
    for i in range(2, 10): # 全部1はonly_flagたてない。
        # 2～9の個数 0の個数
        print(counts[i], counts[0])
        if counts[i] + counts[0] == N * N:
            print(f'>>> {i} only')
            only_flag = 1
            OM = i
        # ほとんど OM だけど 違うのが 10 個未満ある
        elif N * N - (counts[i] + counts[0]) < 10:
            print('like prob 055!')
            idx55 = np.where((da_org2 != 0)&(da_org2 != i))[0]
            print(idx55)

## ミラーが1個のとき(1x1のときも含む)
E = np.count_nonzero(da_org)
if E == 1:
    coords = np.nonzero(da_org)
    colist = list(zip(*coords))
    print(da_org[colist[0][0], colist[0][1]])
    for i in range(da_org[colist[0][0], colist[0][1]] - 1):
        print(f'{colist[0][0]} ', end='', flush=True)
    print(f'{colist[0][0]}', flush=True)
    exit(0)
## ミラーが0個のとき(1x1のときも含む)
elif E == 0:
    print('0', flush=True)
    exit(0)


# 時間は評価されないので不要になった。
### ねじれ
#row_counts = np.count_nonzero(da_org, axis=1)
#col_counts = np.count_nonzero(da_org, axis=0)
#if np.all(row_counts <= 1) and np.all(col_counts <= 1):
# coords = np.nonzero(da_org)
# colist = list(zip(*coords))
# tb = 0
# pl = []
# for r, c in colist:
# tb += da_org[r, c]
# for i in range(da_org[r, c]):
# pl.append(r)
# print(tb, flush=True)
# plstr = ' '.join(str(a) for a in pl)
# print(plstr, flush=True)
# exit(0)

# 発射位置と方向（int32）
p2rc = np.zeros((4*N, 2), dtype=np.int32)
p2direc = np.zeros((4*N, 2), dtype=np.int32)
for p in range(4*N):
    side, offset = divmod(p, N)
    if side == 0: # 上辺 左→右
        p2rc[p] = (offset, 0)
        p2direc[p] = (0, 1)
    elif side == 1: # 右辺 上→下
        p2rc[p] = (N-1, offset)
        p2direc[p] = (-1, 0)
    elif side == 2: # 下辺 右→左
        p2rc[p] = (N-offset-1, N-1)
        p2direc[p] = (0, -1)
    else: # 左辺 下→上
        p2rc[p] = (0, N-offset-1)
        p2direc[p] = (1, 0)


@njit(cache=True)
def has_common_bitboard(board1, board2):
    for i in range(board1.shape[0]):
        if (board1[i] & board2[i]) != 0:
            return True
    return False

@njit(cache=True)
def add_bitboard(r, c, bitboard, board_width=64):
    flat_index = r * board_width + c
    array_index = flat_index // board_width
    bit_index = flat_index % board_width

    bitboard[array_index] |= (uint64(1) << uint64(bit_index))

    return bitboard

#-----------------------------------
# Numba: single_pikan（mda は 1D int32 を想定）
#-----------------------------------
@njit
def single_pikan(ppp, mda_flat, N, p2rc, p2direc):
    del_count = 0
    ref_count = 0
    cur_r, cur_c = p2rc[ppp, 0], p2rc[ppp, 1]
    dx, dy = p2direc[ppp, 0], p2direc[ppp, 1]

    rr = np.zeros(N, dtype=np.int64)

    while 0 <= cur_r < N and 0 <= cur_c < N:
        idx = cur_r * N + cur_c
        val = mda_flat[idx]
        if val != 0:
            rr = add_bitboard(cur_r, cur_c, rr, N)
            ref_count += 1
            #rr[idx] = 1
            sign = 1 if val > 0 else -1
            new_abs = abs(val) - 1
            if new_abs == 0:
                mda_flat[idx] = 0
                del_count += 1
            else:
                mda_flat[idx] = sign * new_abs

            tmp = dx
            dx = dy * sign
            dy = tmp * sign

        cur_r += dx
        cur_c += dy

    return ref_count, del_count, rr

#-----------------------------------
# 全ピカンの初期値生成
#-----------------------------------
@njit(parallel=True, cache=True)
def first_all_pikan(mda_flat, N, p2rc, p2direc):
    hq_ref = np.zeros(4 * N, dtype=np.int32)
    hq_del = np.zeros(4 * N, dtype=np.int32)
    rr_all = np.zeros((4*N, N), dtype=np.int64)

    # MODIFICATION: No .ravel() needed, mda_flat is already 1D.
    mda_flat0 = mda_flat

    for ppp in prange(4 * N):
        mda_work = mda_flat0.copy()
        ref_count, del_count, rr = single_pikan(ppp, mda_work, N, p2rc, p2direc)
        hq_ref[ppp] = -ref_count
        hq_del[ppp] = -del_count
        rr_all[ppp, :] = rr

    out = []
    for i in range(4 * N):
        out.append((hq_ref[i], hq_del[i], i, rr_all[i, :]))
    return out

#-----------------------------------
# 全ピカンの更新
#-----------------------------------
def update_all_pikan(mda_flat, N, p2rc, p2direc, cur_rr, hq):
    new_hq = []

    #for refc, delc, ppp, rr in sorted(hq):
    for refc, delc, ppp, rr in hq:
        if has_common_bitboard(cur_rr, rr):

            mda_work = mda_flat.copy()
            (
                ref_count,
                del_count,
                update_rr
            ) = single_pikan(ppp, mda_work, N, p2rc, p2direc)
            #heapq.heappush(new_hq, (ref_count*-1, del_count*-1, ppp, update_rr))
            new_hq.append((ref_count*-1, del_count*-1, ppp, update_rr))
        else:
            #heapq.heappush(new_hq, (refc, delc, ppp, rr))
            new_hq.append((refc, delc, ppp, rr))

    return new_hq

@njit
def update_all_pikan_nb(mda_flat, N, p2rc, p2direc,
 hq_ref, hq_del, hq_ppp, hq_rr, cur_rr):
    """
    hq_ref, hq_del, hq_ppp: 1D int32 arrays of length 4*N
    hq_rr: 2D int8 array, shape (4*N, N*N)
    cur_rr: 1D int8 array, shape (N*N,)
    """
    new_hq_ref = np.empty_like(hq_ref)
    new_hq_del = np.empty_like(hq_del)
    new_hq_ppp = np.empty_like(hq_ppp)
    new_hq_rr = np.empty_like(hq_rr)

    # ソート済みのインデックス (ref + del の合計で降順)
    scores = hq_ref + hq_del
    indices = np.argsort(-scores) # 降順

    for idx in prange(hq_ref.shape[0]):
        i = indices[idx]
        refc, delc, ppp = hq_ref[i], hq_del[i], hq_ppp[i]
        rr = hq_rr[i, :]

        if has_common_bitboard(cur_rr, rr):
            mda_work = mda_flat.copy()
            ref_count, del_count, update_rr = single_pikan(ppp, mda_work, N, p2rc, p2direc)
            new_hq_ref[idx] = -ref_count
            new_hq_del[idx] = -del_count
            new_hq_ppp[idx] = ppp
            new_hq_rr[idx, :] = update_rr
        else:
            new_hq_ref[idx] = refc
            new_hq_del[idx] = delc
            new_hq_ppp[idx] = ppp
            new_hq_rr[idx, :] = rr

    return new_hq_ref, new_hq_del, new_hq_ppp, new_hq_rr

@njit(cache=True)
def has_common_nb(rr1, rr2):
    for i in range(rr1.shape[0]):
        if rr1[i] and rr2[i]:
            return True
    return False

def has_common(rr1, rr2):
    for i in range(rr1.size):
        if rr1[i] & rr2[i]:
            return True
    return False

def dump_hq(hq):
    print('--- dump_hq ---')
    for hq_rc, hq_dc, hq_ppp, hq_rr in sorted(hq):
        print(' ', hq_rc, hq_dc, hq_ppp, hq_rr)

def dump_fhq(fhq):
    print('--- dump_fhq ---')
    for tr, rc, dc, ppp, path, rr, mda, hq in sorted(fhq):
        print(f'tr: {tr}, rc: {rc}, dc: {dc}, ppp: {ppp}')
        print(f'path: {path}')
        print(f'rr: {rr}')
        print(f'mda: {mda}')
        for hq_rc, hq_dc, hq_ppp, hq_rr in sorted(hq):
            print(' ', hq_rc, hq_dc, hq_ppp, hq_rr)

####################################
# 探索ステップ
####################################
def next_condition(AAA, SSS, fhq):

    #print('begin next_condition')

    global gNNN
    global gPATH

    #dump_fhq(fhq)
    #dupdup = defaultdict(int)

    remain_flag = 0

    dd_path_count = defaultdict(int)
    dseen = set()
    next_fhq = []

    top_AAA_fhq = heapq.nsmallest(AAA, fhq)

    # MODIFICATION: mda_flat is now a 1D array.
    for total_refc, refc, delc, ppp, path, rr, mda_flat, hq in top_AAA_fhq:

        #print('total_refc:', total_refc)
        #print('refc:', refc)
        #print('delc:', delc)

        #dupdup[ppp] += 1

        #if dupdup[ppp] > 3:
        # print('dupdup')
        # continue

        path_key = tuple(path)
        if dd_path_count[path_key] > SSS:
            continue
        dd_path_count[path_key] += 1

        # MODIFICATION: No need to ravel, just copy the 1D array.
        mda_work_flat = mda_flat.copy()

        (ref_count, del_count, rr) = single_pikan(ppp, mda_work_flat, N, p2rc, p2direc)

        dkey = mda_work_flat.tobytes()
        if dkey in dseen:
            continue
        dseen.add(dkey)

        m = np.count_nonzero(mda_work_flat)
        if m == 0:
            curNNN = len(path) + 1
            print(" curNNN", curNNN, "AAA", AAA, "SSS", SSS)
            if curNNN < gNNN:
                print("* curNNN", curNNN, "AAA", AAA, "SSS", SSS)
                if baibai_flag:
                    gNNN = curNNN * OM
                    path.append(ppp)
                    gPATH = ' '.join(str(a) for a in path for _ in range(OM))
                else:
                    gNNN = curNNN
                    gPATH = ' '.join(str(a) for a in path)
                    gPATH = gPATH + ' ' + str(ppp)
                return [], -1
            return [], -1

        if ref_count != 0:
            remain_flag = 1

        hq_ref, hq_del, hq_ppp, hq_rr = hq
        new_hq_ref, new_hq_del, new_hq_ppp, new_hq_rr = update_all_pikan_nb(
            mda_work_flat, N, p2rc, p2direc, hq_ref, hq_del, hq_ppp, hq_rr, rr
        )
        next_hq = (new_hq_ref, new_hq_del, new_hq_ppp, new_hq_rr)

        for i in range(len(new_hq_ref)):
            nrefc = new_hq_ref[i]
            ndelc = new_hq_del[i]
            nppp = new_hq_ppp[i]
            nrr = new_hq_rr[i]
            tt = total_refc + nrefc
            ppath = path + [ppp]
            heapq.heappush(next_fhq, (tt, nrefc, ndelc, nppp, ppath, nrr, mda_work_flat.copy(), next_hq))
            #etime = time.time()
            #print(f'after update push fhq elaps time: {etime - stime:.5f}')

    # # MODIFICATION: Pass the modified 1D array directly. No reshape needed.
    # next_hq = first_all_pikan_noheap(mda_work_flat, N, p2rc, p2direc)
    # for nrefc, ndelc, nppp, rr in sorted(next_hq):
    # tt = total_refc + nrefc
    # ppath = path + [ppp]
    # # MODIFICATION: Push the modified 1D array to the heap.
    # heapq.heappush(next_fhq, (tt, nrefc, ndelc, nppp, ppath, rr, mda_work_flat.copy()))

    #print("===")
    #for nnn in next_fhq:
    # print("**")
    # print('tt, nrefc, ndelc, ppp', nnn[0], nnn[1], nnn[2], nnn[3])
    # print('path', nnn[4])
    # print('rr', nnn[5])
    # print('mda', nnn[6])
    # print('hq:')
    # for mmm in nnn[7]:
    # print(' ', mmm[0], mmm[1], mmm[2])
    # print(' ', mmm[3])

    return next_fhq, remain_flag

#-----------------------------------
# main
#-----------------------------------
if __name__ == "__main__":

    #global OM
    #global only_flag


    # MODIFICATION: Pass the 1D mda_org.
    #stime = time.time()
    hq0 = first_all_pikan(mda_org, N, p2rc, p2direc)
    #etime = time.time()
    #print(f'first_all_pikan elaps time: {etime - stime:.5f}')

    FI64 = 64
    top64 = sorted(hq0)[:FI64]

    baibai_flag = 0
    all_same_refc = len({refc for refc, delc, ppp, rr in top64}) == 1

    print('all_same_refc = ', all_same_refc)

    #------taka
    #all_same_refc = False


    print('only_flag = ', only_flag)
    if all_same_refc:
        print('>>> 上位64が全部同じ数')

    if only_flag and grid_only:
        print(f'>>> mda_org ÷ {OM} する')
        mda_org = mda_org // OM
        baibai_flag = 1
        print(mda_org)
    else:
        print('>>> 上位64にいろんな数')




    FIRST_NUM_TOP = 20
    top_first = sorted(hq0)[:FIRST_NUM_TOP]

    hq_ref, hq_del, hq_ppp, hq_rr = zip(*[(ref, delc, ppp, rr) for ref, delc, ppp, rr in hq0])
    hq_ref = np.array(hq_ref, dtype=np.int32)
    hq_del = np.array(hq_del, dtype=np.int32)
    hq_ppp = np.array(hq_ppp, dtype=np.int32)
    hq_rr = np.array(hq_rr, dtype=np.int64)

    fhq0 = []
    for refc, delc, ppp, rr in top_first:
        mda = mda_org.copy()
        total_refc = refc
        heapq.heappush(fhq0, (total_refc, refc, delc, ppp, [], rr, mda, (hq_ref, hq_del, hq_ppp, hq_rr)))

    haba = int(sys.argv[1])
    ssss = int(sys.argv[2])
    aaasss = [(haba, ssss)]
    # aaasss = [(30, 2), (30, 3), (30, 4), (30, 5), (30, 6)]
    # aaasss = [(40, 2), (40, 3), (40, 4), (40, 5), (40, 6)]
    # aaasss = [(50, 2), (50, 3), (50, 4), (50, 5), (50, 6)]
    # aaasss = [(60, 2), (60, 3), (60, 4), (60, 5), (60, 6)]
    # aaasss = [(70, 2), (70, 3), (70, 4), (70, 5), (70, 6)]
    # aaasss = [(80, 2), (80, 3), (80, 4), (80, 5), (80, 6)]
    # aaasss = [(20, 2), (20, 3), (20, 4), (20, 5), (20, 6),
        # (30, 2), (30, 3), (30, 4), (30, 5), (30, 6),
        # (40, 2), (40, 3), (40, 4), (40, 5), (40, 6),
        # (50, 2), (50, 3), (50, 4), (50, 5), (50, 6),
        # (60, 2), (60, 3), (60, 4), (60, 5), (60, 6),
        # (70, 2), (70, 3), (70, 4), (70, 5), (70, 6),
        # (80, 2), (80, 3), (80, 4), (80, 5), (80, 6)]

    # (100, 8), (150, 5), (200, 5), (300, 5)]
    #aaasss = [(100, 2), (100, 3), (100, 4), (100, 5), (100, 6), (100, 7), (60, 7), (70, 7), (80, 8), (90, 8), (100, 9), (150, 5), (200, 5), (300, 5) ]
    #aaasss = [(20, 2), (20, 3), (20, 4), (100, 5), (100, 6)]
    #aaasss = [(500, 3), (500, 2)]

    #if N <= 7:
    # aaasss = [(20, 2), (20, 3), (20, 4), (20, 5), (100, 2), (100, 3), (100, 4)]

    for AAA, SSS in aaasss:
        print("-------------- AAA", AAA, "SSS", SSS)
        #print('gNNN', gNNN)
        cur_fhq = fhq0
        t = 1000

        while t > 0:
            #print(f'call next_con, t = {t}')
            next_fhq, remain_flag = next_condition(AAA, SSS, cur_fhq)
            if remain_flag == -1:
                break
            if remain_flag:
                cur_fhq = next_fhq
            else:
                if not next_fhq:
                    break
                tr, rc, dc, ppp, path, rr, mda, hq = heapq.heappop(next_fhq)
                path.pop()
                curNNN = len(path)
                if curNNN < gNNN:
                    print(" curNNN", curNNN, "AAA", AAA, "SSS", SSS)
                    if baibai_flag:
                        gNNN = curNNN * 9
                        gPATH = ' '.join(str(a) for a in path for _ in range(OM))
                    else:
                        gNNN = curNNN
                        gPATH = ' '.join(str(a) for a in path)
                t -= 1

    if gNNN == 1001:
        tr, rc, dc, ppp, path, rr, mda, hq = heapq.heappop(next_fhq)
        gNNN = 1000
        gPATH = ' '.join(str(a) for a in path[0:1000])

    print(gNNN, flush=True)
    print(gPATH, flush=True)
    sys.exit(0)
