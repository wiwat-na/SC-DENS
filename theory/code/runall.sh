for sc in A1_2gauss2d_strong A4_2gauss3d_strong H4_imbal20_2d A5_2gauss2d_moderate; do
 for rho in 0.3 0.4 0.5 0.6 0.7; do
  python3 -B thm2_check.py ../results/out_${sc}_${rho}.json $sc 2000 200 $rho
 done
done
python3 -B thm2_check.py ../results/out_H4_n10000_0.5.json H4_imbal20_2d 10000 60 0.5
