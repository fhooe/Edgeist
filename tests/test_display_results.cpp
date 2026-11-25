// What the displays of the network show (boards/common/include/edgeist_results.h): the line a board
// sends for the class a model recognised, the table a board keeps of the newest result of every
// stream, the rows a display gets from it, and the text in double size of the OLED driver
// (boards/common/drivers/ssd1306) that the Heltec WiFi Kit 8 shows such rows with.

#include "test_support.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "edgeist_board.h"
#include "edgeist_results.h"
#include "ssd1306.h"

namespace {

// What the firmware's table handed to the display last, and how often it did.
std::vector<std::string> g_shown;
int g_shows = 0;

} // namespace

extern "C" void board_display_rows(const char* const* rows, std::size_t count)
{
    g_shown.assign(rows, rows + count);
    ++g_shows;
}

namespace {

auto line_of(const char* stream, const char* label, unsigned per_cent) -> std::string
{
    char line[EDGEIST_RESULT_LINE_BYTES];
    const auto length = edgeist_result_format(line, sizeof(line), stream, label, per_cent);
    return std::string(line, length);
}

auto result_of(const char* stream, const char* label, unsigned per_cent, std::uint32_t sender = 0) -> edgeist_result_t
{
    edgeist_result_t result {};
    EXPECT_TRUE(edgeist_result_parse(line_of(stream, label, per_cent).c_str(), &result) == 1);
    result.sender = sender;
    return result;
}

auto rows_of(const edgeist_results_t& table) -> std::vector<std::string>
{
    char rows[EDGEIST_RESULT_STREAMS][EDGEIST_RESULT_ROW_BYTES];
    const auto count = edgeist_results_rows(&table, rows, EDGEIST_RESULT_STREAMS);
    std::vector<std::string> out;
    for (std::size_t i = 0; i < count; ++i) {
        out.emplace_back(rows[i]);
    }
    return out;
}

void test_a_result_is_a_line_of_text()
{
    EXPECT_TRUE(line_of("", "Kippen", 93) == std::string("class\t\tKippen\t93"));
    EXPECT_TRUE(line_of("c6", "Schütteln", 100) == std::string("class\tc6\tSchütteln\t100"));
    EXPECT_TRUE(line_of("c6", "Ruhe", 250) == std::string("class\tc6\tRuhe\t100")); // more than certain is certain

    edgeist_result_t result {};
    EXPECT_TRUE(edgeist_result_parse("class\tpsoc\tSchütteln\t7", &result) == 1);
    EXPECT_TRUE(std::string(result.stream) == std::string("psoc"));
    EXPECT_TRUE(std::string(result.label) == std::string("Schütteln"));
    EXPECT_EQ(static_cast<int>(result.per_cent), 7);
    EXPECT_TRUE(edgeist_result_parse("class\t\tRuhe\t0\r\n", &result) == 1); // a line end may follow
    EXPECT_TRUE(std::string(result.stream) == std::string(""));

    // Everything else is a status line: the displays do not show it.
    for (const char* line : { "Sensoren: Kippen 93 %", "Adresse 10.42.1.24 (DHCP)", "Test 3/6: MobileNetV2 verteilt", "class", "class\t", "class\tc6\tKippen",
             "class\tc6\t\t93", "class\tc6\tKippen\t", "class\tc6\tKippen\t101", "class\tc6\tKippen\t9x", "class\tc6\tKippen\t-1", "Class\tc6\tKippen\t93",
             " class\tc6\tKippen\t93", "class\ta_stream_name_that_is_too_long\tKippen\t93", "" }) {
        if (edgeist_result_parse(line, &result) != 0) {
            testsupport::fail("a status line is not a result", __FILE__, __LINE__, line);
        }
    }
    EXPECT_TRUE(edgeist_result_parse(nullptr, &result) == 0);

    // Names that are too long are cut between two characters; a tab or a line end in a name is a blank.
    const auto cut = result_of("a-stream-name-far-too-long", "Ein sehr langer Klassenname mit Ümläuten", 50);
    EXPECT_TRUE(std::string(cut.stream) == std::string("a-stream-na")); // 11 bytes
    EXPECT_TRUE(std::string(cut.label) == std::string("Ein sehr langer Klassenname")); // 27 bytes
    const auto umlaut = result_of("", "ÄÄÄÄÄÄÄÄÄÄÄÄÄÄ", 50); // 14 x 2 bytes: 27 fit, the 14th Ä would be split
    EXPECT_TRUE(std::string(umlaut.label) == std::string("ÄÄÄÄÄÄÄÄÄÄÄÄÄ"));
    EXPECT_TRUE(std::string(result_of("a\tb", "x\ny", 1).stream) == std::string("a b"));
    EXPECT_TRUE(std::string(result_of("a\tb", "x\ny", 1).label) == std::string("x y"));

    char small[EDGEIST_RESULT_LINE_BYTES - 1];
    EXPECT_EQ(edgeist_result_format(small, sizeof(small), "", "Ruhe", 1), std::size_t { 0 });
}

void test_one_stream_gives_the_class_and_its_probability()
{
    edgeist_results_t table {};
    EXPECT_TRUE(rows_of(table).empty());
    const auto first = result_of("", "Kippen", 93);
    EXPECT_TRUE(edgeist_results_take(&table, &first, 1000) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "Kippen", "93 %" }));
    // The same again changes nothing a display shows; another probability or class does.
    const auto same = result_of("", "Kippen", 93);
    EXPECT_TRUE(edgeist_results_take(&table, &same, 3000) == 0);
    const auto surer = result_of("", "Kippen", 97);
    EXPECT_TRUE(edgeist_results_take(&table, &surer, 5000) == 1);
    const auto other = result_of("", "Ruhe", 97);
    EXPECT_TRUE(edgeist_results_take(&table, &other, 7000) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "Ruhe", "97 %" }));
}

void test_several_streams_give_a_row_each()
{
    edgeist_results_t table {};
    const auto c6 = result_of("c6", "Kippen", 93, 0x0A2A0109U);
    const auto psoc = result_of("psoc", "Ruhe", 99, 0x0A2A0109U);
    EXPECT_TRUE(edgeist_results_take(&table, &c6, 100) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "c6: Kippen 93 %" })); // a stream with a name: one row, also alone
    EXPECT_TRUE(edgeist_results_take(&table, &psoc, 200) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "c6: Kippen 93 %", "psoc: Ruhe 99 %" }));
    const auto c6_again = result_of("c6", "Schütteln", 71, 0x0A2A0109U);
    EXPECT_TRUE(edgeist_results_take(&table, &c6_again, 300) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "c6: Schütteln 71 %", "psoc: Ruhe 99 %" })); // in its row

    // Two boards that each report a stream without a name: two rows, not one that flickers.
    edgeist_results_t two {};
    const auto sensors = result_of("", "Kippen", 93, 0x0A2A0109U);
    const auto camera = result_of("", "Katze", 80, 0x0A2A0136U);
    EXPECT_TRUE(edgeist_results_take(&two, &sensors, 100) == 1);
    EXPECT_TRUE(edgeist_results_take(&two, &camera, 200) == 1);
    EXPECT_TRUE(edgeist_results_take(&two, &sensors, 300) == 0);
    EXPECT_TRUE(rows_of(two) == (std::vector<std::string> { "Kippen 93 %", "Katze 80 %" }));
}

void test_a_result_nobody_repeats_leaves_the_table()
{
    edgeist_results_t table {};
    const auto c6 = result_of("c6", "Kippen", 93);
    const auto psoc = result_of("psoc", "Ruhe", 99);
    const auto f767 = result_of("f767", "Ruhe", 60);
    EXPECT_TRUE(edgeist_results_take(&table, &c6, 1000) == 1);
    EXPECT_TRUE(edgeist_results_take(&table, &psoc, 1000) == 1);
    EXPECT_TRUE(edgeist_results_take(&table, &f767, 1000) == 1);
    EXPECT_TRUE(edgeist_results_expire(&table, 1000 + EDGEIST_RESULT_TIMEOUT_MS) == 0); // exactly the timeout: still there
    // c6 and f767 are heard of again, psoc is not.
    EXPECT_TRUE(edgeist_results_take(&table, &c6, 9000) == 0);
    EXPECT_TRUE(edgeist_results_take(&table, &f767, 9000) == 0);
    EXPECT_TRUE(edgeist_results_expire(&table, 1001 + EDGEIST_RESULT_TIMEOUT_MS) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "c6: Kippen 93 %", "f767: Ruhe 60 %" })); // the order stays
    EXPECT_TRUE(edgeist_results_expire(&table, 1001 + EDGEIST_RESULT_TIMEOUT_MS) == 0);
    // It comes back: behind the others, as a stream that appears now.
    EXPECT_TRUE(edgeist_results_take(&table, &psoc, 12000) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "c6: Kippen 93 %", "f767: Ruhe 60 %", "psoc: Ruhe 99 %" }));
    EXPECT_TRUE(edgeist_results_expire(&table, 9001 + EDGEIST_RESULT_TIMEOUT_MS) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "psoc: Ruhe 99 %" }));
    EXPECT_TRUE(edgeist_results_expire(&table, 12001 + EDGEIST_RESULT_TIMEOUT_MS) == 1);
    EXPECT_TRUE(rows_of(table).empty());

    // The millisecond counter of a board wraps after 49 days: the ages are differences.
    edgeist_results_t wrap {};
    const std::uint32_t before = 0xFFFFFF00U;
    EXPECT_TRUE(edgeist_results_take(&wrap, &c6, before) == 1);
    EXPECT_TRUE(edgeist_results_expire(&wrap, before + 5000U) == 0); // 0x00001288 after the wrap
    EXPECT_TRUE(edgeist_results_take(&wrap, &c6, before + 5000U) == 0);
    EXPECT_TRUE(edgeist_results_expire(&wrap, before + 5000U + EDGEIST_RESULT_TIMEOUT_MS + 1U) == 1);
}

void test_more_streams_than_rows()
{
    edgeist_results_t table {};
    const char* names[] = { "a", "b", "c", "d" };
    for (std::uint32_t i = 0; i < 4; ++i) {
        const auto result = result_of(names[i], "Ruhe", 10 + i);
        EXPECT_TRUE(edgeist_results_take(&table, &result, 1000 + i * 100) == 1);
    }
    const auto again = result_of("a", "Ruhe", 10);
    EXPECT_TRUE(edgeist_results_take(&table, &again, 2000) == 0); // a is heard of again: b is now the oldest
    const auto fifth = result_of("e", "Kippen", 50);
    EXPECT_TRUE(edgeist_results_take(&table, &fifth, 2100) == 1);
    EXPECT_TRUE(rows_of(table) == (std::vector<std::string> { "a: Ruhe 10 %", "c: Ruhe 12 %", "d: Ruhe 13 %", "e: Kippen 50 %" }));
}

void test_the_display_gets_results_and_nothing_else()
{
    g_shown.clear();
    g_shows = 0;
    // Status lines of every kind are not for the display.
    for (const char* line : { "Adresse 10.42.1.24 (DHCP)", "Verbund: bereit", "Quelle c6: sendet", "Anlernen: Kippen", "Test 1/6 PASS", "TCP: 12 Mbit/s" }) {
        EXPECT_TRUE(edgeist_display_line(line, 0x0A2A0118U, 100) == 0);
    }
    EXPECT_EQ(g_shows, 0);

    EXPECT_TRUE(edgeist_display_line("class\t\tKippen\t93", 0x0A2A0118U, 1000) == 1);
    EXPECT_EQ(g_shows, 1);
    EXPECT_TRUE(g_shown == (std::vector<std::string> { "Kippen", "93 %" }));
    EXPECT_TRUE(edgeist_display_line("class\t\tKippen\t93", 0x0A2A0118U, 3000) == 1); // the repetition: a result, nothing new to draw
    EXPECT_EQ(g_shows, 1);
    edgeist_display_tick(3000 + EDGEIST_RESULT_TIMEOUT_MS);
    EXPECT_EQ(g_shows, 1);
    edgeist_display_tick(3001 + EDGEIST_RESULT_TIMEOUT_MS); // the head is gone: the display forgets the class
    EXPECT_EQ(g_shows, 2);
    EXPECT_TRUE(g_shown.empty());

    edgeist_display_result("", "Ruhe", 88, 20000); // a board that recognises something itself
    EXPECT_TRUE(g_shown == (std::vector<std::string> { "Ruhe", "88 %" }));
    edgeist_display_tick(20001 + EDGEIST_RESULT_TIMEOUT_MS);
    EXPECT_TRUE(g_shown.empty());
}

// --- The OLED ------------------------------------------------------------------------------------------

int g_bus_writes = 0;

auto bus_write(void*, const std::uint8_t*, std::size_t) -> int
{
    ++g_bus_writes;
    return 0;
}

auto pixel(const ssd1306_t& display, unsigned x, unsigned y) -> bool
{
    return (display.frame[y / 8U][x] & (1U << (y % 8U))) != 0U;
}

auto new_display(ssd1306_t& display) -> void
{
    const sensor_i2c_t bus { bus_write, nullptr, nullptr, nullptr };
    EXPECT_EQ(ssd1306_init(&display, &bus, 32, 0), 0);
}

void test_text_in_double_size_is_the_font_twice_as_large()
{
    ssd1306_t small {};
    ssd1306_t large {};
    new_display(small);
    new_display(large);
    const char* text = "Sch\xFCtteln 93%"; // Latin-1, 12 characters
    ssd1306_text_row(&small, 0, text, 0);
    ssd1306_text_row2(&large, 0, text);
    unsigned lit = 0;
    for (unsigned y = 0; y < 8U; ++y) {
        for (unsigned x = 0; x < 60U; ++x) { // 12 characters of 5 columns
            const bool on = pixel(small, x, y);
            lit += on ? 1U : 0U;
            if (pixel(large, 2U * x, 2U * y) != on || pixel(large, 2U * x + 1U, 2U * y) != on || pixel(large, 2U * x, 2U * y + 1U) != on
                || pixel(large, 2U * x + 1U, 2U * y + 1U) != on) {
                testsupport::fail("a pixel of the font is 2 x 2 pixels in double size", __FILE__, __LINE__);
                return;
            }
        }
    }
    EXPECT_TRUE(lit > 100U); // the text is there at all
    for (unsigned y = 0; y < 16U; ++y) {
        for (unsigned x = 120U; x < SSD1306_WIDTH; ++x) {
            EXPECT_TRUE(!pixel(large, x, y)); // right of the 12 columns: dark
        }
    }
    for (unsigned y = 16U; y < 32U; ++y) {
        for (unsigned x = 0; x < SSD1306_WIDTH; ++x) {
            EXPECT_TRUE(!pixel(large, x, y)); // the second row was not written
        }
    }

    // A 13th character does not fit and is left out; the second row takes pages 2 and 3; a third does not exist.
    ssd1306_t cut {};
    new_display(cut);
    ssd1306_text_row2(&cut, 0, "Sch\xFCtteln 93%X");
    EXPECT_TRUE(std::memcmp(cut.frame, large.frame, sizeof(cut.frame)) == 0);
    ssd1306_text_row2(&large, 1, "93 %");
    bool second = false;
    for (unsigned x = 0; x < 40U; ++x) {
        second = second || large.frame[2][x] != 0U || large.frame[3][x] != 0U;
    }
    EXPECT_TRUE(second);
    const ssd1306_t before = large;
    ssd1306_text_row2(&large, 2, "nowhere");
    EXPECT_TRUE(std::memcmp(before.frame, large.frame, sizeof(large.frame)) == 0);

    // Only the pages that changed go over the bus: the same text again sends nothing.
    EXPECT_EQ(ssd1306_flush(&large), 0);
    g_bus_writes = 0;
    ssd1306_text_row2(&large, 0, text);
    ssd1306_text_row2(&large, 1, "93 %");
    EXPECT_EQ(ssd1306_flush(&large), 0);
    EXPECT_EQ(g_bus_writes, 0);
    ssd1306_text_row2(&large, 1, "94 %");
    EXPECT_EQ(ssd1306_flush(&large), 0);
    EXPECT_EQ(g_bus_writes, 2 * (1 + 4)); // two pages, each a window command and four transfers of 32 bytes
}

} // namespace

int main()
{
    RUN_TEST(test_a_result_is_a_line_of_text);
    RUN_TEST(test_one_stream_gives_the_class_and_its_probability);
    RUN_TEST(test_several_streams_give_a_row_each);
    RUN_TEST(test_a_result_nobody_repeats_leaves_the_table);
    RUN_TEST(test_more_streams_than_rows);
    RUN_TEST(test_the_display_gets_results_and_nothing_else);
    RUN_TEST(test_text_in_double_size_is_the_font_twice_as_large);
    return testsupport::finish("display results");
}
