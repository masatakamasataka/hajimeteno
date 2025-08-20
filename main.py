#!/usr/bin/python3

import time
import sys
import numpy as np
import heapq
from threading import Timer
import signal
import os
from collections import defaultdict, deque
from simple.funcs import SimpleFunc

np.set_printoptions(threshold=np.inf, linewidth=np.inf)

oboe = {}
gNNN = 1001
gPATH = ''

timeout = False

def timeout_handler():
    global timeout
    timeout = True

ti = Timer(14.0, timeout_handler)
ti.daemon = True
ti.start()

lines = [line.strip() for line in sys.stdin if line.strip()]

N = int(lines[0])
f = SimpleFunc(N)

Tmax = 1000

direction_map = {'R': 1, 'L': -1, '.': 0}

ma_org = np.array([
    [direction_map[char] for char in line]
    for line in lines[1:N+1]
], dtype=np.int8)

da_org = np.array([
    [int(char) for char in line]
    for line in lines[N+1:N*2+1]
], dtype=np.int8)

M = np.count_nonzero(da_org)

mda_org = ma_org*da_org

def next_condition(AAA, SSS, fhq):

    global gNNN
    global gPATH
    global timeout

    remain_flag = 0

    top_AAA_fhq = heapq.nsmallest(AAA, fhq)

    dseen = set()

    ddd = defaultdict(int)
    nddd = defaultdict(int)
    next_fhq = []
    for total_refc, refc, delc, ppp, rr, path, mda, hq in top_AAA_fhq:
        if timeout:
            print('case1')
            print(gNNN)
            print(gPATH)
            exit(0)

        path_key = tuple(path)
        if ddd[path_key] > SSS:
            continue;
        else:
            ddd[path_key] += 1

        mda_work = mda.copy()

        (
            ref_count,
            del_count,
            deleted_route,
            delete_record
        ) = f.single_pikan(ppp, mda_work)

        dkey = mda_work.tobytes()
        if dkey not in dseen:
            dseen.add(dkey)
            dflag = 1
        else:
            continue

        m = np.count_nonzero(mda_work)
        if m == 0:
            curNNN = len(path) + 1
            if curNNN < gNNN:
                print("         curNNN", curNNN, "AAA", AAA, "SSS", SSS)
                gNNN = curNNN
                gPATH = ' '.join(str(a) for a in path)
                gPATH = gPATH + ' ' + str(ppp)

                return [], -1

        if ref_count:
            remain_flag = 1

        if dkey not in oboe:
            next_hq = f.update_all_pikan2_noheap(mda_work, deleted_route, hq)
            oboe[dkey] = next_hq
        else:
            next_hq = oboe[dkey]

        for nrefc, ndelc, nppp, nrr in sorted(next_hq):
            tt = total_refc + nrefc
            ppath = path + [ppp]

            heapq.heappush(next_fhq, (tt, nrefc, ndelc, nppp, deleted_route, ppath, mda_work, next_hq))

    return next_fhq, remain_flag

FIRST_NUM_TOP = 20

hq0 = f.first_all_pikan_noheap(mda_org, N)
top10s = sorted(hq0)[:FIRST_NUM_TOP]

fhq0 = []
for refc, delc, ppp, rr in top10s:
    mda = mda_org.copy()
    total_refc = refc

    heapq.heappush(fhq0, (total_refc, refc, delc, ppp, rr, [], mda, hq0))

sss0 = 2
sss1 = 9

for AAA in range(20, 41, 10):
    for SSS in range(3, 4, 1):
        print("-------------- AAA", AAA, "SSS", SSS)
        cur_fhq = fhq0
        t = 1000
        if timeout:
            print(gNNN)
            print(gPATH)
            exit(0)
        while t > 0:
            next_fhq, remain_flag = next_condition(AAA, SSS, cur_fhq)
            if remain_flag == -1:
                break;
            if remain_flag:
                cur_fhq = next_fhq
            else:
                tr, rc, dc, ppp, rr, path, mda, hq = heapq.heappop(next_fhq)
                path.pop()
                curNNN = len(path)
                if curNNN < gNNN:
                    print("         curNNN", curNNN, "AAA", AAA, "SSS", SSS)
                    gNNN = curNNN
                    gPATH = ' '.join(str(a) for a in path)
            t -= 1

print('case2')
print('>>>', gNNN)
print('>>>', gPATH)
exit(0)
