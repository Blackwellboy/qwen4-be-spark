#!/bin/bash
# after post.sh: the needles (needle.py was missing in the first pass), then the second A/B
cd ~/rb
until grep -q POST_DONE post/post.log; do sleep 60; done; sleep 30
PHASES=needleN scripts/post.sh > post3.out 2>&1
sleep 30; TAG=2 ORDER="N R|R N|N R" scripts/abrb.sh > ab2.out 2>&1; echo AB2_DONE >> ab2.out
