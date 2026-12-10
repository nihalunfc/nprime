/* gaphist.c: exact gap histogram of the primes in [lo, hi), one process per chunk.
 *
 * Study Q1f (open forecasts at larger scales). A mod-30 wheel segmented sieve of Eratosthenes:
 * one byte holds the 8 numbers 30k + {1,7,11,13,17,19,23,29}; primes 7..19 are removed by copying
 * a pre-sieved pattern (period 7*11*13*17*19 = 323323 bytes); primes 23..sqrt(hi) are crossed off
 * along 8 arithmetic progressions each (step p bytes, fixed bit). Primes below 2^16 work in L2-sized
 * sub-blocks; larger primes cross the whole 2 MiB segment.
 *
 * Usage: gaphist LO HI      (LO < HI <= 2^63; primes p with LO <= p < HI)
 * Output (stdout, one line each): count, first, last, then "g n" for every gap g with n > 0
 * (gaps between consecutive primes inside [lo, hi) only; the caller joins chunks).
 * Primes 2, 3, 5 are never reported; the caller adds them.
 *
 * Build: cc -O3 -march=native -o gaphist gaphist.c -lm
 * Author: Nihal Vellaramkallingal Sulaiman. MIT licence.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef SEGB
#define SEGB (1u << 21)
#endif        /* bytes per segment: 2 MiB = 62,914,560 integers */
#ifndef SUBB
#define SUBB (1u << 17)
#endif        /* sub-block for small primes: 128 KiB */
#ifndef SMALLP
#define SMALLP 131072u
#endif
#define GMAX 8192

static const int R[8] = {1, 7, 11, 13, 17, 19, 23, 29};
static int bit_of[30];

typedef struct { uint64_t off[8]; uint32_t p; uint8_t mask[8]; } sp_t;

static uint32_t *small_primes(uint32_t n, uint32_t *cnt) {
    uint8_t *s = calloc(n + 1, 1);
    uint32_t c = 0;
    for (uint32_t i = 2; (uint64_t)i * i <= n; i++)
        if (!s[i]) for (uint64_t j = (uint64_t)i * i; j <= n; j += i) s[j] = 1;
    for (uint32_t i = 2; i <= n; i++) c += !s[i];
    uint32_t *P = malloc(sizeof(uint32_t) * (c + 1));
    c = 0;
    for (uint32_t i = 2; i <= n; i++) if (!s[i]) P[c++] = i;
    free(s);
    *cnt = c;
    return P;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: gaphist LO HI\n"); return 2; }
    uint64_t lo0 = strtoull(argv[1], 0, 10), hi0 = strtoull(argv[2], 0, 10);
    if (lo0 >= hi0) { fprintf(stderr, "need LO < HI\n"); return 2; }
    uint64_t lo = lo0 - lo0 % 30, hi = hi0 + (30 - hi0 % 30) % 30;   /* wheel-aligned cover */
    for (int i = 0; i < 30; i++) bit_of[i] = -1;
    for (int i = 0; i < 8; i++) bit_of[R[i]] = i;

    uint64_t sq = (uint64_t)sqrtl((long double)hi);
    while (sq * sq > hi) sq--;
    while ((sq + 1) * (sq + 1) <= hi) sq++;
    uint32_t np_;
    uint32_t *P = small_primes((uint32_t)sq + 1, &np_);

    /* pre-sieve pattern for 7, 11, 13, 17, 19 */
    const uint32_t PER = 7u * 11 * 13 * 17 * 19;
    uint8_t *pat = malloc(PER + SEGB);
    memset(pat, 0xff, PER + SEGB);
    const int pre[5] = {7, 11, 13, 17, 19};
    for (int a = 0; a < 5; a++) {
        int p = pre[a];
        for (uint64_t k = 0; k < (uint64_t)PER + SEGB; k++) {
            for (int b = 0; b < 8; b++) {
                uint64_t n = 30 * k + R[b];
                if (n % p == 0) pat[k] &= (uint8_t)~(1u << b);
            }
            if (k >= PER) pat[k] = pat[k - PER];
        }
    }

    /* sieving primes 23..sq */
    uint32_t ns = 0;
    sp_t *S = malloc(sizeof(sp_t) * np_);
    uint64_t lob = lo / 30;
    for (uint32_t i = 0; i < np_; i++) {
        uint64_t p = P[i];
        if (p < 23) continue;
        sp_t *e = &S[ns++];
        e->p = (uint32_t)p;
        uint64_t qmin = lo / p; if (qmin * p < lo) qmin++;
        if (qmin < p) qmin = p;
        for (int b = 0; b < 8; b++) {
            /* smallest q >= qmin with q = R[b] mod 30 */
            uint64_t q = qmin - qmin % 30 + R[b];
            if (q < qmin) q += 30;
            uint64_t m = p * q;            /* m >= lo, m coprime to 30 */
            e->off[b] = m / 30 - lob;      /* byte offset from the chunk start */
            e->mask[b] = (uint8_t)~(1u << bit_of[m % 30]);
        }
    }
    free(P);

    uint64_t nbytes = (hi - lo) / 30;
    uint8_t *seg = aligned_alloc(64, SEGB + 64);
    static uint64_t hist[GMAX];
    memset(hist, 0, sizeof hist);
    uint64_t count = 0, first = 0, last = 0;

    for (uint64_t s0 = 0; s0 < nbytes; s0 += SEGB) {
        uint64_t len = nbytes - s0 < SEGB ? nbytes - s0 : SEGB;
        uint64_t end = s0 + len;
        memcpy(seg, pat + (lob + s0) % PER, len);
        if (lo == 0 && s0 == 0) {          /* 1 is not prime; 7..19 are */
            seg[0] &= (uint8_t)~1u;
            seg[0] |= (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5);
        }
        /* small primes, sub-block by sub-block */
        uint32_t i = 0;
        for (uint64_t b0 = s0; b0 < end; b0 += SUBB) {
            uint64_t b1 = b0 + SUBB < end ? b0 + SUBB : end;
            for (i = 0; i < ns && S[i].p < SMALLP; i++) {
                sp_t *e = &S[i];
                uint64_t p = e->p;
                for (int b = 0; b < 8; b++) {
                    uint64_t o = e->off[b];
                    uint8_t mk = e->mask[b];
                    while (o < b1) { seg[o - s0] &= mk; o += p; }
                    e->off[b] = o;
                }
            }
        }
        /* large primes over the whole segment */
        for (; i < ns; i++) {
            sp_t *e = &S[i];
            uint64_t p = e->p;
            for (int b = 0; b < 8; b++) {
                uint64_t o = e->off[b];
                if (o >= end) continue;
                uint8_t mk = e->mask[b];
                do { seg[o - s0] &= mk; o += p; } while (o < end);
                e->off[b] = o;
            }
        }
        /* scan */
        uint64_t base = lo + 30 * s0;
        uint64_t nw = (len + 7) / 8;
        if (len % 8) memset(seg + len, 0, 8 - len % 8);
        const uint64_t *w64 = (const uint64_t *)seg;
        for (uint64_t w = 0; w < nw; w++) {
            uint64_t x = w64[w];
            while (x) {
                int t = __builtin_ctzll(x);
                x &= x - 1;
                uint64_t n = base + 30 * (8 * w + (t >> 3)) + R[t & 7];
                if (n < lo0 || n >= hi0) continue;
                if (count) {
                    uint64_t g = n - last;
                    hist[g < GMAX ? g : GMAX - 1]++;
                } else first = n;
                last = n;
                count++;
            }
        }
    }
    printf("%llu\n%llu\n%llu\n", (unsigned long long)count, (unsigned long long)first, (unsigned long long)last);
    for (int g = 0; g < GMAX; g++) if (hist[g]) printf("%d %llu\n", g, (unsigned long long)hist[g]);
    return 0;
}
