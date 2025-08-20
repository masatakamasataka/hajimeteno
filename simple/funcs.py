#!/usr/bin/python3.11

import numpy as np
import heapq
from collections import defaultdict, deque
import time

class SimpleFunc:
    def __init__(self, N):
        self.N = N

        self.p2rc = [None] * (4 * N)
        self.p2direc = [None] * (4 * N)

        for p in range(4 * N):
            side, offset = divmod(p, N)
            if side == 0:        # 上辺 左→右
                self.p2rc[p] = (offset, 0)
                self.p2direc[p] = (0, 1)
            elif side == 1:      # 右辺 上→下
                self.p2rc[p] = (N - 1, offset)
                self.p2direc[p] = (-1, 0)
            elif side == 2:      # 下辺 右→左
                self.p2rc[p] = (N - offset - 1, N - 1)
                self.p2direc[p] = (0, -1)
            else:                # 左辺 下→上
                self.p2rc[p] = (0, N - offset - 1)
                self.p2direc[p] = (1, 0)

    def first_all_pikan_noheap(self, mda, N):
        hq = []

        for ppp in range(N * 4):
            work_mda = mda.copy()
            (
                ref_count,
                del_count,
                ref_record,
                del_record
            ) = self.single_pikan(ppp, work_mda)

            hq.append((ref_count*-1, del_count*-1, ppp, ref_record))

        return hq


    def outout(self, fname, array):
        with open(fname, 'w') as f:
            for a in array:
                for b in a:
                    if b < 0:
                        f.write(f'{b:3d}')
                    else:
                        f.write(f'{b:3d}')
                f.write("\n")

    def single_pikan(self, ppp, mda):
        del_count = 0
        ref_count = 0
        cur_r, cur_c = self.p2rc[ppp]
        cur_direc = self.p2direc[ppp]

        route_record = set()
        delete_record = set()

        while True:
            mval = mda[cur_r, cur_c]

            if mval != 0:
                route_record.add((cur_r, cur_c))
                ref_count += 1

                sign = 1 if mval > 0 else -1
                new_abs = abs(mval) - 1
                if new_abs == 0:
                    mda[cur_r, cur_c] = 0
                    delete_record.add((cur_r, cur_c))
                    del_count += 1
                else:
                    mda[cur_r, cur_c] = sign * new_abs

                cur_direc = (cur_direc[1] * sign, cur_direc[0] * sign)

            next_r = cur_r + cur_direc[0]
            next_c = cur_c + cur_direc[1]

            if next_r < 0 or next_r >= self.N or next_c < 0 or next_c >= self.N:
                return ref_count, del_count, route_record, delete_record

            cur_r, cur_c = next_r, next_c

    def update_all_pikan2_noheap(self, mda, deleted_route, hq):

        new_hq = []

        for refc, delc, ppp, rr in sorted(hq):

            if deleted_route&rr:

                work_mda = mda.copy()
                (
                    ref_count,
                    del_count,
                    ref_record,
                    del_record
                ) = self.single_pikan(ppp, work_mda)

                new_hq.append((ref_count*-1, del_count*-1, ppp, ref_record))
            else:
                new_hq.append((refc, delc, ppp, rr))

        return new_hq

    def update_all_pikan2(self, mda, deleted_route, hq):

        new_hq = []

        for refc, delc, ppp, rr in sorted(hq):

            if deleted_route&rr:

                work_mda = mda.copy()
                (
                    ref_count,
                    del_count,
                    ref_record,
                    del_record
                ) = self.single_pikan(ppp, work_mda)

                heapq.heappush(new_hq, (ref_count*-1, del_count*-1, ppp, ref_record))
            else:
                heapq.heappush(new_hq, (refc, delc, ppp, rr))

        return new_hq

    def first_all_pikan(self, mda, N):
        hq = []

        for ppp in range(N * 4):
            work_mda = mda.copy()
            (
                ref_count,
                del_count,
                ref_record,
                del_record
            ) = self.single_pikan(ppp, work_mda)

            heapq.heappush(hq, (ref_count*-1, del_count*-1, ppp, ref_record))

        return hq
