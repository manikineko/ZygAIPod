// Fast host-side FP32/BF16 -> Q4_0 (and BF16 -> FP32) tensor quantizer.
// Reads a manifest of tensor commands from stdin:
//   Q4_FP32 <src_path> <byte_offset> <num_floats>
//   Q4_BF16 <src_path> <byte_offset> <num_floats>
//   F32_FP32 <src_path> <byte_offset> <num_floats>
//   F32_BF16 <src_path> <byte_offset> <num_floats>
// and streams the quantized QLM1 weight payload directly to <out_path>.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float scale;
    uint8_t qs[16];
} q4_0_block;

static inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void quantize_block_32(const float *w, q4_0_block *blk)
{
    float amax = 0.0f;
    for (int i = 0; i < 32; i++)
    {
        float a = w[i] < 0.0f ? -w[i] : w[i];
        if (a > amax) amax = a;
    }
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (7.0f / amax) : 0.0f;
    blk->scale = d;
    for (int k = 0; k < 16; k++)
    {
        float v0 = w[k] * id;
        float v1 = w[k + 16] * id;
        int q0 = (int)(v0 >= 0.0f ? v0 + 0.5f : v0 - 0.5f) + 8;
        int q1 = (int)(v1 >= 0.0f ? v1 + 0.5f : v1 - 0.5f) + 8;
        if (q0 < 1) q0 = 1; else if (q0 > 15) q0 = 15;
        if (q1 < 1) q1 = 1; else if (q1 > 15) q1 = 15;
        blk->qs[k] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "Usage: %s <output_weights.bin>\n", argv[0]);
        return 1;
    }
    FILE *out = fopen(argv[1], "wb");
    if (!out)
    {
        perror("fopen out");
        return 1;
    }

    char cur_src[1024] = "";
    FILE *in = NULL;

    char line[2048];
    float fbuf[32 * 256];
    uint16_t bbuf[32 * 256];
    q4_0_block qbuf[256];

    while (fgets(line, sizeof(line), stdin))
    {
        char mode[32], path[1024];
        unsigned long long offset = 0, count = 0;
        if (sscanf(line, "%31s %1023s %llu %llu", mode, path, &offset, &count) != 4)
            continue;

        if (strcmp(path, cur_src) != 0)
        {
            if (in) fclose(in);
            in = fopen(path, "rb");
            if (!in)
            {
                perror(path);
                fclose(out);
                return 1;
            }
            snprintf(cur_src, sizeof(cur_src), "%s", path);
        }
        if (fseeko(in, (off_t)offset, SEEK_SET) != 0)
        {
            perror("fseeko");
            return 1;
        }

        int is_q4 = (strncmp(mode, "Q4_", 3) == 0);
        int is_bf16 = (strstr(mode, "BF16") != NULL);

        if (is_q4 && (count % 32) != 0)
        {
            fprintf(stderr, "Q4 tensor count %llu not multiple of 32\n", count);
            return 1;
        }

        unsigned long long rem = count;
        while (rem > 0)
        {
            unsigned long long chunk = rem > (32 * 256) ? (32 * 256) : rem;
            if (is_bf16)
            {
                if (fread(bbuf, sizeof(uint16_t), (size_t)chunk, in) != (size_t)chunk)
                {
                    fprintf(stderr, "short read bf16\n");
                    return 1;
                }
                for (unsigned long long i = 0; i < chunk; i++)
                    fbuf[i] = bf16_to_f32(bbuf[i]);
            }
            else
            {
                if (fread(fbuf, sizeof(float), (size_t)chunk, in) != (size_t)chunk)
                {
                    fprintf(stderr, "short read fp32\n");
                    return 1;
                }
            }

            if (is_q4)
            {
                size_t nb = (size_t)(chunk / 32);
                for (size_t b = 0; b < nb; b++)
                    quantize_block_32(fbuf + b * 32, &qbuf[b]);
                fwrite(qbuf, sizeof(q4_0_block), nb, out);
            }
            else
            {
                fwrite(fbuf, sizeof(float), (size_t)chunk, out);
            }
            rem -= chunk;
        }
    }

    if (in) fclose(in);
    fclose(out);
    return 0;
}
