/* The newlib system calls of the starter: stdout and stderr go to the console (main.c), there is
 * no file system and no input. */
#include <errno.h>
#include <sys/stat.h>

void starter_console_write(const char* text, int length);

int _write(int file, const char* data, int length)
{
    if (file != 1 && file != 2) {
        errno = EBADF;
        return -1;
    }
    starter_console_write(data, length);
    return length;
}

int _read(int file, char* data, int length)
{
    (void)file;
    (void)data;
    (void)length;
    return 0;
}

int _close(int file)
{
    (void)file;
    return -1;
}

int _lseek(int file, int offset, int whence)
{
    (void)file;
    (void)offset;
    (void)whence;
    return 0;
}

int _fstat(int file, struct stat* status)
{
    (void)file;
    status->st_mode = S_IFCHR;
    return 0;
}

int _isatty(int file)
{
    (void)file;
    return 1;
}
