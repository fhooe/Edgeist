/* Sipeed M0S Dock (Bouffalo Lab BL616, T-Head E907): memcpy(), memmove() and memset() in place of
 * Picolibc's. Written by hand.
 *
 * Bouffalo Lab's toolchain builds Picolibc 1.8.10 for size in every variant (__PREFER_SIZE_OVER_SPEED
 * in its picolibc.h): its memcpy(), memmove() and memset() handle one byte per pass of a loop, 6 cycles
 * per byte on this core (memset() 4). These move words: 0.7 cycles per byte when source and
 * destination lie at the same offset in a word, 2.3 otherwise (memset() 0.4; measured with 4 KiB).
 * Bouffalo's SDK replaces Picolibc's functions as well, with NuttX's.
 *
 * Every word access is aligned. The core handles misaligned loads and stores of the cached memory in
 * hardware, but one of the uncached memory (the WLAN's buffers in the WRAM, the USB buffers, every
 * address 0x2xxxxxxx) is a fault, and these functions copy from and to that memory as well: a source
 * at another offset in a word than the destination is read in aligned words and shifted into place.
 * That reads up to three bytes in front of the source and behind its end, inside the aligned words
 * that hold its first and last byte.
 *
 * Built with -fno-builtin -fno-tree-loop-distribute-patterns (CMakeLists.txt): the compiler must not
 * turn the byte loops back into calls of these functions. */
#include <stddef.h>
#include <stdint.h>

/* An aligned word that may hold bytes of any type. */
typedef uint32_t __attribute__((may_alias)) word_t;

/* Front to back. Every pass reads before it writes, so that memmove() may use it for a destination
 * below the source as well. */
static void copy_forward(unsigned char *d, const unsigned char *s, size_t count)
{
    if (count >= 8U) {
        while (((uintptr_t)d & 3U) != 0U) {
            *d++ = *s++;
            --count;
        }
        const unsigned offset = (unsigned)((uintptr_t)s & 3U);
        if (offset == 0U) {
            for (; count >= 16U; count -= 16U, d += 16, s += 16) {
                const word_t w0 = ((const word_t *)s)[0];
                const word_t w1 = ((const word_t *)s)[1];
                const word_t w2 = ((const word_t *)s)[2];
                const word_t w3 = ((const word_t *)s)[3];
                ((word_t *)d)[0] = w0;
                ((word_t *)d)[1] = w1;
                ((word_t *)d)[2] = w2;
                ((word_t *)d)[3] = w3;
            }
            for (; count >= 4U; count -= 4U, d += 4, s += 4) {
                *(word_t *)d = *(const word_t *)s;
            }
        } else {
            /* The source starts `offset` bytes into an aligned word: each word of the destination is
               the upper bytes of one aligned source word and the lower bytes of the next. */
            const unsigned low = offset * 8U;
            const unsigned high = 32U - low;
            const word_t *source = (const word_t *)(s - offset);
            const size_t words = count / 4U;
            word_t current = *source++;
            for (size_t i = 0; i < words; ++i, d += 4) {
                const word_t next = *source++;
                *(word_t *)d = (current >> low) | (next << high);
                current = next;
            }
            s += words * 4U;
            count -= words * 4U;
        }
    }
    while (count-- != 0U) {
        *d++ = *s++;
    }
}

void *memcpy(void *restrict destination, const void *restrict source, size_t count)
{
    copy_forward(destination, source, count);
    return destination;
}

void *memmove(void *destination, const void *source, size_t count)
{
    unsigned char *d = destination;
    const unsigned char *s = source;
    /* The destination below the source, or behind its end: front to back. */
    if ((uintptr_t)d - (uintptr_t)s >= count) {
        copy_forward(d, s, count);
        return destination;
    }
    /* The destination overlaps the source from above: back to front, every pass reading before it
       writes. In words when both ends lie at the same offset in a word, else byte by byte (rare). */
    d += count;
    s += count;
    if (count >= 8U && (((uintptr_t)d ^ (uintptr_t)s) & 3U) == 0U) {
        while (((uintptr_t)d & 3U) != 0U) {
            *--d = *--s;
            --count;
        }
        for (; count >= 16U; count -= 16U) {
            d -= 16;
            s -= 16;
            const word_t w0 = ((const word_t *)s)[0];
            const word_t w1 = ((const word_t *)s)[1];
            const word_t w2 = ((const word_t *)s)[2];
            const word_t w3 = ((const word_t *)s)[3];
            ((word_t *)d)[3] = w3;
            ((word_t *)d)[2] = w2;
            ((word_t *)d)[1] = w1;
            ((word_t *)d)[0] = w0;
        }
        for (; count >= 4U; count -= 4U) {
            d -= 4;
            s -= 4;
            *(word_t *)d = *(const word_t *)s;
        }
    }
    while (count-- != 0U) {
        *--d = *--s;
    }
    return destination;
}

void *memset(void *destination, int value, size_t count)
{
    unsigned char *d = destination;
    const unsigned char byte = (unsigned char)value;
    if (count >= 8U) {
        while (((uintptr_t)d & 3U) != 0U) {
            *d++ = byte;
            --count;
        }
        const word_t word = 0x01010101U * byte;
        for (; count >= 16U; count -= 16U, d += 16) {
            ((word_t *)d)[0] = word;
            ((word_t *)d)[1] = word;
            ((word_t *)d)[2] = word;
            ((word_t *)d)[3] = word;
        }
        for (; count >= 4U; count -= 4U, d += 4) {
            *(word_t *)d = word;
        }
    }
    while (count-- != 0U) {
        *d++ = byte;
    }
    return destination;
}
