# edgeist-classify: a camera model on image files (classify.cpp), on the PC and on a Linux board.
# The models come from make_models.py (README.md); the test runs one if it is there.
add_executable(edgeist-classify classify.cpp)
target_link_libraries(edgeist-classify PRIVATE edgeist::runtime)
edgeist_apply_common_options(edgeist-classify)
