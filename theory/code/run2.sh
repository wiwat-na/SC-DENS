while pgrep -f runall.sh >/dev/null; do sleep 5; done
for sc in A1_2gauss2d_strong A4_2gauss3d_strong H4_imbal20_2d; do
 for rho in 0.8 0.9; do python3 -B thm2_check.py ../results/out_${sc}_${rho}.json $sc 2000 200 $rho; done
done
