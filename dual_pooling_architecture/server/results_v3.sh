#!/bin/bash
# Every table of dual pooling v3 (ablation_plan.md, section 8), written from the result files into results_v3/.
#   [JOBS=6] bash results_v3.sh [RESAMPLES]        on the server, in its main folder; unfinished comparisons are left out or show fewer runs
cd "$(dirname "$0")" || exit 1
source env.sh
R=${1:-10000}; O=results_v3; mkdir -p $O
ALL="outputs/M outputs/V3 outputs/T1 outputs/T2 outputs/T3"
HELA="helabert_small_new helabert_base"; OTHER="sinbert_small xlm_roberta_base sinbert_large"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # the server is shared: at most six jobs at a time unless it is idle, one thread each
run() {         # run FILE SCRIPT ARGS...: a table appears when it is complete; an .err file stays only if it failed
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-6}" ]; do wait -n; done
    { nice python "${@:2}" > "$O/$1.part" 2> "$O/$1.err" && mv "$O/$1.part" "$O/$1" && rm "$O/$1.err"; } &
}
run main.md final_tables.py $ALL --models $HELA --show head_A head_P --reps "$R" --tex $O/main.tex
run heads.md final_tables.py $ALL --models $HELA --first 5 --show head_A head_P head_B head_F head_A_hlr1e-3 head_P_hlr1e-3 --reps "$R" --tex $O/heads.tex
run claims.md claims.py $ALL --reps "$R"
run ablations.md final_tables.py $ALL --models $HELA --first 5 --base head_V3cls --reps "$R" --tex $O/ablations.tex \
    --show head_V3cls head_V3clsz head_V3cold head_V3zero head_V3zerob head_V3mean head_V3att head_V3rand head_V3norel head_V3deep head_V3seen head_V3train
# heads that start at zero (8.19; with the intercept: V3zerob 8.20, V3clsz 8.23): v3 against them, v3's architecture against the standard head when both start so (D11), what this start brings to the standard head
run zero.md final_tables.py $ALL --models $HELA --first 5 --base head_V3zerob --show head_V3zerob head_V3clsz head_V3zero head_A0 head_V3cold head_A --reps "$R"
run zero_arch.md final_tables.py $ALL --models $HELA --first 5 --ref head_V3zerob --base head_V3clsz --show head_V3clsz head_A head_P head_B head_F head_A0 head_V3cold --reps "$R"
run zero_std.md final_tables.py $ALL --models $HELA --first 5 --ref head_V3clsz --base head_A --show head_A head_P head_A0 --reps "$R"
run encoders.md final_tables.py $ALL --models $HELA $OTHER --first 5 --show head_A head_F --reps "$R" --tex $O/encoders.tex
run other_encoders.md final_tables.py $ALL --models $OTHER --show head_A head_B head_F --reps "$R"
export PYTHONPATH=.
run paper_tasks.md repo/dual_pooling_architecture/server/paper_report.py v3/paper_*.jsonl --vs A V1 P F A@50 P@50 --show A P V1 F A@50 P@50 --tex $O/paper_tasks.tex
run paper_tasks_1epoch.md repo/dual_pooling_architecture/server/paper_report.py v3/paper_*.jsonl --epochs 1 --full A \
    --vs A A@50 P P@50 V1 --show A P V1 A@50 P@50 --tex $O/paper_tasks_1epoch.tex
for e in 0 1; do        # which part does it (8.14): all epochs, one epoch
    run paper_parts_e$e.md repo/dual_pooling_architecture/server/paper_report.py v3/paper_*.jsonl --epochs $e --vs V3cls V3mean V3att --show A V3cls V3mean V3att --tex $O/paper_parts_e$e.tex
    run paper_solved_e$e.md repo/dual_pooling_architecture/server/paper_report.py v3/paper_*.jsonl --epochs $e --ref V3cls --vs A --show A
    run paper_zero_e$e.md repo/dual_pooling_architecture/server/paper_report.py v3/paper_*.jsonl --epochs $e --vs V3zerob V3clsz --show A V3clsz V3zerob        # 8.19, 8.20, 8.23
    run paper_zero_arch_e$e.md repo/dual_pooling_architecture/server/paper_report.py v3/paper_*.jsonl --epochs $e --ref V3zerob --vs V3clsz A A@50 P@50 V1 --show A V3clsz V1 A@50 P@50
    run paper_zero_std_e$e.md repo/dual_pooling_architecture/server/paper_report.py v3/paper_*.jsonl --epochs $e --ref V3clsz --vs A --show A
done
run lr.md repo/dual_pooling_architecture/server/lr_report.py v3/lr_*.jsonl --vs A P V1        # every head at its own best learning rate (8.13, 8.18)
run published.md repo/dual_pooling_architecture/server/lr_report.py v3/lr_*.jsonl --vs V1 A P --at 2e-5        # the published head on Sinhala-GLUE (8.18)
run published_std.md repo/dual_pooling_architecture/server/lr_report.py v3/lr_*.jsonl --ref V1 --vs A P --at 2e-5
if [ -s v3/glue_b.jsonl ]; then
    run published_base.md repo/dual_pooling_architecture/server/lr_report.py v3/glue_b.jsonl --vs V1 A
    run published_std_base.md repo/dual_pooling_architecture/server/lr_report.py v3/glue_b.jsonl --ref V1 --vs A
fi
if ls v3/seeds_*.jsonl > /dev/null 2>&1; then        # another random start in every run (8.22, 8.24): lab runs in the folder format of the harness
    nice python repo/dual_pooling_architecture/server/lab_outputs.py v3/seeds_*.jsonl --out outputs/S > $O/seeds_runs.log
    nice python repo/dual_pooling_architecture/server/lab_outputs.py v3/seeds_*.jsonl --out outputs/S2 --skip-failed helabert_base sinbert_small xlm_roberta_base > $O/seeds_ok_runs.log
    run seeds_ok.md final_tables.py outputs/S2 --models $HELA --show head_A head_P head_V1 head_V3clsz head_F+z head_V3zerob --reps "$R"        # without the runs that collapsed (8.26)
    run seeds_ok_claims.md claims.py outputs/S2 --reps "$R"
    nice python repo/dual_pooling_architecture/server/lab_outputs.py v3/seeds_*.jsonl --out outputs/S3 --skip-failed helabert_base sinbert_small xlm_roberta_base --skip-collapsed > $O/seeds_end_runs.log
    run seeds_end_claims.md claims.py outputs/S3 --reps "$R"                                           # ... and without the STS runs that collapsed later (8.26, third view)
    run seeds_ok_zero.md final_tables.py outputs/S2 --models $HELA --ref head_V3zerob --base head_V3clsz --show head_V3clsz head_F+z head_A head_P head_V1 --reps "$R"
    run seeds_ok_encoders.md final_tables.py outputs/S2 --models sinbert_small xlm_roberta_base --show head_A head_P head_V3zerob --reps "$R"
    run seeds.md final_tables.py outputs/S --models $HELA --show head_A head_P head_V1 head_V3clsz head_F+z head_V3zerob --reps "$R" --tex $O/seeds.tex
    run seeds_claims.md claims.py outputs/S --reps "$R"
    run seeds_zero.md final_tables.py outputs/S --models $HELA --ref head_V3zerob --base head_V3clsz --show head_V3clsz head_F+z head_A head_P head_V1 --reps "$R"
    run seeds_encoders.md final_tables.py outputs/S --models sinbert_small xlm_roberta_base --show head_A head_P head_V3zerob --reps "$R" --tex $O/seeds_encoders.tex
    for n in 250 1000; do        # few rows (8.10)
        run lc_$n.md final_tables.py outputs/S --models $HELA --ref head_V3_n$n --base head_A_n$n --show head_A_n$n head_P_n$n head_P_hlr1e-3_n$n head_V3clsz_n$n head_V3zerob_n$n --reps "$R" --tex $O/lc_$n.tex
        run lc_zero_$n.md final_tables.py outputs/S --models $HELA --ref head_V3zerob_n$n --base head_V3clsz_n$n --show head_V3clsz_n$n head_A_n$n head_P_n$n --reps "$R"
    done
fi
LO="nice python repo/dual_pooling_architecture/server/lab_outputs.py"
if ls v3/base20*_nhp.jsonl > /dev/null 2>&1; then        # own starts with the 20 new runs on base, broken runs repeated (8.39, 8.42, 8.43); small: the runs of 8.22, none of them broken
    $LO v3/seeds_s[12].jsonl v3/seeds_c1.jsonl v3/base20*_*.jsonl --out outputs/SB > $O/own_runs.log
    run own.md final_tables.py outputs/SB --models $HELA --show head_A head_P head_V1 head_V3clsz head_V3cls head_F+z head_V3zerob --reps "$R"
    run own_zero.md final_tables.py outputs/SB --models $HELA --ref head_V3zerob --base head_V3clsz --show head_V3clsz head_F+z head_A head_P head_V1 head_V3cold --reps "$R"
    run own_claims.md claims.py outputs/SB --reps "$R"
fi
if [ -s v3/base40_old_v3.jsonl ]; then        # the second experiment on base: is it the pooling? (8.47; the two trained heads, then v3; tools/eval_base40.py has the planned test)
    $LO v3/base40_*.jsonl --out outputs/S40 > $O/base40_runs.log
    run base40.md final_tables.py outputs/S40 --models helabert_base --ref head_V3zerob --base head_V3clsz --show head_V3clsz head_V3 --reps "$R"
    run base40_solved.md final_tables.py outputs/S40 --models helabert_base --base head_V3clsz --show head_V3clsz --reps "$R"
fi
if ls v3/enc_*_main_long.jsonl > /dev/null 2>&1; then        # the other encoders, runs 0 to 4, broken runs repeated (8.40, 8.41, 8.44); enc_lr_*: other learning rates, see tools/eval_encoders.py
    $LO v3/enc_*_main_*.jsonl v3/enc_*_parts_*.jsonl v3/seeds_e[1-4].jsonl v3/seeds_e6.jsonl --out outputs/SE > $O/enc_runs.log
    run enc_main.md final_tables.py outputs/SE --models sinbert_small sinbert_large si_roberta_mc4 xlm_roberta_base infoxlm_large --show head_A head_P head_V1 head_V3clsz head_V3zerob --reps "$R"
    run enc_zero.md final_tables.py outputs/SE --models sinbert_small sinbert_large si_roberta_mc4 xlm_roberta_base infoxlm_large --ref head_V3zerob --base head_V3clsz --show head_V3clsz head_A head_P head_V1 --reps "$R"
    run enc_parts.md final_tables.py outputs/SE --models sinbert_small sinbert_large si_roberta_mc4 xlm_roberta_base infoxlm_large --base head_V3cls --show head_V3cls head_V3mean head_V3att head_V3rand head_V3norel head_V3seen head_V3train head_V3cold --reps "$R"
fi
if ls v3/set8_*_long.jsonl > /dev/null 2>&1; then        # batches of 8 at 1e-5, the settings that the benchmark's authors used for their public models (8.45, 8.46, 8.53)
    $LO $(ls v3/set8_*.jsonl v3/enc_own_1e5.jsonl v3/enc_own_xlm_1e5.jsonl 2> /dev/null) --settings :b8:lr1e-05 --out outputs/S8 > $O/set8_runs.log
    run set8.md final_tables.py outputs/S8 --models $HELA sinbert_small infoxlm_large --show head_A head_P head_V1 --reps "$R"
    run set8_claims.md claims.py outputs/S8 --reps "$R"
fi
[ -d outputs/S2 ] && CUDA_VISIBLE_DEVICES="" run which_start.md repo/dual_pooling_architecture/server/which_start.py --glue outputs/S2 --harness outputs/M outputs/V3 --paper v3/paper_*.jsonl --tex $O/which_start.tex        # solved or trained from the best constant (8.27)
run length_sts.md repo/dual_pooling_architecture/server/length_report.py v3/lr_sts*.jsonl v3/len_*.jsonl --tex $O/sts_length.tex        # STS trained for longer (8.15)
for m in $HELA; do
    run curves_$m.md repo/dual_pooling_architecture/server/curves.py v3/paper_*.jsonl --model $m --tex $O/curves_$m.tex        # score after every epoch
done
run movement.md repo/dual_pooling_architecture/server/movement.py v3/*.jsonl
run paper_tables.log repo/dual_pooling_architecture/server/paper_tables.py --out $O/tex --reps "$R"        # the LaTeX tables of dual_pooling_v3.tex
run stability.md repo/dual_pooling_architecture/server/stability.py $ALL --heads head_A head_P head_B head_F head_V3 --lab v3/*.jsonl --list        # sudden drops of the dev score, collapsed runs
run runs.md summarize.py $ALL --ref head_V3 --vs head_A head_P        # restarts, best dev score, minutes per run of every head
wait
ls -l $O
