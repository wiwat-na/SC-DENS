#!/bin/bash
# $1 = dec lo, $2 = dec hi, $3 = out
q="SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmdec, pmra_error, pmdec_error, phot_g_mean_mag, ruwe FROM gaiadr3.gaia_source WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE(35.15, 57.14, 1.0)) AND phot_g_mean_mag < 18 AND dec >= $1 AND dec < $2"
for t in 1 2 3; do
 curl -s -m 300 -o "$3" "https://gea.esac.esa.int/tap-server/tap/sync" --data-urlencode "REQUEST=doQuery" --data-urlencode "LANG=ADQL" --data-urlencode "FORMAT=csv" --data-urlencode "QUERY=$q"
 head -c 9 "$3" | grep -q source_id && { echo "$1 $2 ok $(($(wc -l <"$3")-1))"; exit 0; }
 echo "$1 $2 fail try $t: $(grep -o 'value="[0-9]*"' "$3"|tail -1)"; sleep 5
done
