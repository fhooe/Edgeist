// The camera driver of the Raspberry Pi boards (boards/common/drivers/rpicam/camera_rpicam.c), on the
// PC: fake_rpicam_vid.py stands in for rpicam-vid (EDGEIST_CAMERA_PROGRAM) and sends YUV 4:2:0 frames
// of an image of one colour, in each of the colour spaces libcamera reports; the driver must take them
// in frame by frame, give the newest one as RGB (back within the rounding of the two conversions),
// tell the sensor's name, time out without frames,
// notice when the program ends, and refuse sizes whose planes would be padded.
#include "test_support.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <unistd.h>

#include "edgeist_camera.h"

#ifndef EDGEIST_FAKE_RPICAM
#define EDGEIST_FAKE_RPICAM "boards/common/drivers/rpicam/fake_rpicam_vid.py"
#endif

namespace {

using namespace testsupport;

constexpr unsigned kWidth = 128;
constexpr unsigned kHeight = 96;

auto write_ppm(unsigned r, unsigned g, unsigned b) -> std::string
{
    const std::string path = unique_temp_path("rpicam", ".ppm");
    std::FILE* file = std::fopen(path.c_str(), "wb");
    std::fprintf(file, "P6\n4 4\n255\n");
    for (int i = 0; i < 16; ++i) {
        const unsigned char pixel[3] = { static_cast<unsigned char>(r), static_cast<unsigned char>(g), static_cast<unsigned char>(b) };
        std::fwrite(pixel, 1, 3, file);
    }
    std::fclose(file);
    return path;
}

auto near(int value, int expected) -> bool
{
    return value >= expected - 3 && value <= expected + 3;
}

void frames_of_one_colour(const char* colour_space)
{
    const auto image = write_ppm(200, 100, 50);
    ::setenv("EDGEIST_CAMERA_PROGRAM", EDGEIST_FAKE_RPICAM, 1);
    ::setenv("EDGEIST_FAKE_CAMERA_IMAGE", image.c_str(), 1);
    ::setenv("EDGEIST_FAKE_CAMERA_COLOURSPACE", colour_space, 1);
    ::unsetenv("EDGEIST_FAKE_CAMERA_FRAMES");
    EXPECT_EQ(board_camera_start(kWidth, kHeight, 20), 0);
    std::vector<std::uint8_t> rgb(kWidth * kHeight * 3U);
    std::uint32_t first = 0;
    EXPECT_EQ(board_camera_frame(rgb.data(), 10000, &first), 1);
    EXPECT_TRUE(first >= 1U);
    bool all_near = true;
    for (std::size_t i = 0; i < kWidth * kHeight; ++i) {
        all_near = all_near && near(rgb[i * 3U], 200) && near(rgb[i * 3U + 1U], 100) && near(rgb[i * 3U + 2U], 50);
    }
    EXPECT_TRUE(all_near);
    // The name comes from the log of the camera program, which a thread of its own reads: it may
    // arrive after the first frames.
    for (int i = 0; i < 100 && board_camera_name()[0] == '\0'; ++i) {
        ::usleep(20000);
    }
    EXPECT_TRUE(std::string(board_camera_name()) == "fake");
    std::uint32_t second = 0;
    EXPECT_EQ(board_camera_frame(rgb.data(), 10000, &second), 1);
    EXPECT_TRUE(second > first);
    EXPECT_EQ(board_camera_start(kWidth, kHeight, 20), -1); // runs already
    board_camera_stop();
    EXPECT_EQ(board_camera_frame(rgb.data(), 100, &second), -1);
    std::remove(image.c_str());
    ::unsetenv("EDGEIST_FAKE_CAMERA_COLOURSPACE");
}

// The colour space of the stream comes from libcamera's log; each of the three gives the colour back.
void test_frames_of_one_colour()
{
    frames_of_one_colour("sYCC");
    frames_of_one_colour("Smpte170m");
    frames_of_one_colour("Rec709");
}

void test_timeout_and_end_of_the_program()
{
    ::setenv("EDGEIST_CAMERA_PROGRAM", EDGEIST_FAKE_RPICAM, 1);
    ::unsetenv("EDGEIST_FAKE_CAMERA_IMAGE");
    ::setenv("EDGEIST_FAKE_CAMERA_FRAMES", "2", 1);
    ::unsetenv("EDGEIST_FAKE_CAMERA_EXIT");
    std::vector<std::uint8_t> rgb(kWidth * kHeight * 3U);
    std::uint32_t sequence = 0;
    EXPECT_EQ(board_camera_start(kWidth, kHeight, 20), 0);
    int frames = 0;
    for (int i = 0; i < 2; ++i) {
        frames += board_camera_frame(rgb.data(), 10000, &sequence) == 1 ? 1 : 0;
    }
    EXPECT_TRUE(frames >= 1);
    EXPECT_EQ(board_camera_frame(rgb.data(), 300, &sequence), 0); // no third frame: timeout
    board_camera_stop();

    ::setenv("EDGEIST_FAKE_CAMERA_EXIT", "1", 1); // two frames, then the program ends
    EXPECT_EQ(board_camera_start(kWidth, kHeight, 20), 0);
    int result = 1;
    for (int i = 0; i < 20 && result >= 0; ++i) {
        result = board_camera_frame(rgb.data(), 1000, &sequence);
    }
    EXPECT_EQ(result, -1);
    board_camera_stop();
    ::unsetenv("EDGEIST_FAKE_CAMERA_FRAMES");
    ::unsetenv("EDGEIST_FAKE_CAMERA_EXIT");
}

void test_refused()
{
    ::setenv("EDGEIST_CAMERA_PROGRAM", EDGEIST_FAKE_RPICAM, 1);
    EXPECT_EQ(board_camera_start(100, 96, 5), -1); // width not a multiple of 128
    EXPECT_EQ(board_camera_start(128, 95, 5), -1); // odd height
    ::setenv("EDGEIST_CAMERA_PROGRAM", "/nonexistent/rpicam-vid", 1);
    EXPECT_EQ(board_camera_start(kWidth, kHeight, 5), -1);
    ::unsetenv("EDGEIST_CAMERA_PROGRAM");
}

} // namespace

int main()
{
    RUN_TEST(test_frames_of_one_colour);
    RUN_TEST(test_timeout_and_end_of_the_program);
    RUN_TEST(test_refused);
    return testsupport::finish("Edgeist rpicam camera driver");
}
