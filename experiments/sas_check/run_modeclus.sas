/*  run_modeclus.sas : PROC MODECLUS check for the SC-DENS project (benchmark v2 cells)
    Edit ONLY the next line: the folder that contains data/ (and this file).               */
%let path = /home/uXXXXXXXX/modeclus_check;

/* radii: the 20 radii of our MC20 setting, after each dataset was rescaled so that the
   median distance to the k0-th nearest neighbour is 1 (k0 = max(10, round(n**0.4))).      */
%let r1d = 0.25000000 0.33472603 0.44816605 0.60005136 0.80341123 1.07569059 1.44024654 1.92835200 2.58187840 3.45688757 4.62844095 6.19703857 8.29724036 11.10920914 14.87416568 19.91508143 26.66438420 35.70105337 47.80028677 64.00000000;
%let r2d = 0.50000000 0.57855512 0.66945205 0.77462982 0.89633210 1.03715504 1.20010272 1.38865114 1.60682245 1.85927071 2.15138117 2.48938518 2.88049308 3.33304803 3.85670399 4.46263167 5.16375679 5.97503585 6.91377515 8.00000000;

%let rc = %sysfunc(dcreate(out, &path));   /* creates &path/out (no error if it exists) */

%macro one(cell, inputs, vars, rlist, alpha, tag);
  data work.d;
    infile "&path/data/&cell..csv" dsd firstobs=2;
    input &inputs;
  run;
  proc sort data=work.d; by rep obs; run;
  proc modeclus data=work.d method=1 2 r=&rlist join=&alpha noprint
                outsum=work.s outclus=work.c;
    by rep;
    var &vars;
  run;
  proc export data=work.s outfile="&path/out/outsum_&cell._&tag..csv" dbms=csv replace; run;
  proc export data=work.c outfile="&path/out/outclus_&cell._&tag..csv" dbms=csv replace; run;
  proc datasets library=work nolist; delete d s c; quit;
%mend;

/* uniform 1D (the case the SAS manual reports as liberal), alpha .05 and .10 */
%one(U1D_n50,   rep seed obs x1 true_label, x1, &r1d, 0.05, a05);
%one(U1D_n50,   rep seed obs x1 true_label, x1, &r1d, 0.10, a10);
%one(U1D_n200,  rep seed obs x1 true_label, x1, &r1d, 0.05, a05);
%one(U1D_n200,  rep seed obs x1 true_label, x1, &r1d, 0.10, a10);
%one(U1D_n1000, rep seed obs x1 true_label, x1, &r1d, 0.05, a05);
%one(U1D_n1000, rep seed obs x1 true_label, x1, &r1d, 0.10, a10);
/* power and two estimand-sensitive cases, 2D, alpha .05 */
%one(A1_n500,   rep seed obs x1 x2 true_label, x1 x2, &r2d, 0.05, a05);
%one(H4_n2000,  rep seed obs x1 x2 true_label, x1 x2, &r2d, 0.05, a05);
%one(T7_n2000,  rep seed obs x1 x2 true_label, x1 x2, &r2d, 0.05, a05);

/* record the SAS version with the results */
data work.v; length sysvlong $200; sysvlong = "&sysvlong"; sysscp = "&sysscp"; run;
proc export data=work.v outfile="&path/out/sas_version.csv" dbms=csv replace; run;
