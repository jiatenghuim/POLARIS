# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Test.py
@Author       : Yunchar
@Description  :
@Reference    :
"""

us = [-22.28, -18.59, -19.55, -17.69, -17.21, -17.79, -17.38, -16.69]

leg = [-10.24, -7.71, -10.01, -15.19, -12.35, -10.74, -13.30, -13.17]

ga = [-10.24, -12.57, -13.53, -10.33, -11.19, -15.85, -14.46, -13.17]

cd = [-12.74, -15.07, -13.53, -13.26, -17.21, -15.85, -17.38, -15.35]

sa = [-16.26, -15.07, -16.03, -17.69, -17.21, -17.79, -17.38, -16.69]


def relative_diff(a: list, base: list) -> float:
    assert len(us) == len(base)

    re_diff_tot = 0.
    for i in range(len(a)):
        re_diff = (a[i] - base[i]) / base[i]
        re_diff_tot += re_diff

    re_diff_tot /= len(a)

    return re_diff_tot


if __name__ == "__main__":
    res_1 = relative_diff(a=us, base=ga)
    res_2 = relative_diff(a=us, base=cd)
    res_3 = relative_diff(a=us, base=sa)
    print((res_1 + res_2 + res_3) / 3)
