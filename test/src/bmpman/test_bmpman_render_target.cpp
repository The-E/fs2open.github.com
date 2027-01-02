#include <util/FSTestFixture.h>

#include <bmpman/bmpman.h>
#include <bmpman/bm_internal.h>
#include <graphics/2d.h>

namespace {

class BmpmanRenderTargetTest : public test::FSTestFixture {
 public:
	BmpmanRenderTargetTest() : test::FSTestFixture(INIT_CFILE | INIT_GRAPHICS) {}

 protected:
	int freed = 0;
	int target = -1;

	void SetUp() override {
		test::FSTestFixture::SetUp();

		saved_make = gr_screen.gf_bm_make_render_target;
		gr_screen.gf_bm_make_render_target = [](int, int*, int*, int*, int* mm_lvl, int) {
			*mm_lvl = 1;
			return 1;
		};
		saved_set = gr_screen.gf_bm_set_render_target;
		gr_screen.gf_bm_set_render_target = [](int, int) { return 1; };
		saved_free = gr_screen.gf_bm_free_data;
		gr_screen.gf_bm_free_data = [this](bitmap_slot* slot, bool release) {
			if (release && slot->entry.handle == target)
				++freed;
		};

		target = bm_make_render_target(16, 16, BMP_FLAG_RENDER_TARGET_STATIC);
		ASSERT_GE(target, 0);
	}

	void TearDown() override {
		gr_screen.gf_bm_free_data = saved_free;
		gr_screen.gf_bm_set_render_target = saved_set;
		gr_screen.gf_bm_make_render_target = saved_make;

		test::FSTestFixture::TearDown();
	}

 private:
	decltype(gr_screen.gf_bm_make_render_target) saved_make;
	decltype(gr_screen.gf_bm_set_render_target) saved_set;
	decltype(gr_screen.gf_bm_free_data) saved_free;
};

TEST_F(BmpmanRenderTargetTest, last_reference_frees) {
	EXPECT_EQ(target, bm_add_ref(target));
	EXPECT_EQ(0, bm_release_ref(target));
	EXPECT_TRUE(bm_is_valid(target));
	EXPECT_EQ(0, freed);

	EXPECT_EQ(1, bm_release_ref(target));
	EXPECT_FALSE(bm_is_valid(target));
	EXPECT_EQ(1, freed);
}

TEST_F(BmpmanRenderTargetTest, owner_release_keeps_other_references) {
	bm_add_ref(target);
	EXPECT_EQ(0, bm_release(target, 1));
	EXPECT_TRUE(bm_is_valid(target));

	EXPECT_EQ(1, bm_release_ref(target));
	EXPECT_EQ(1, freed);
}

TEST_F(BmpmanRenderTargetTest, plain_release_does_not_use_a_reference) {
	EXPECT_EQ(0, bm_release(target));
	EXPECT_EQ(0, bm_release(target));
	EXPECT_TRUE(bm_is_valid(target));

	EXPECT_EQ(1, bm_release_ref(target));
}

TEST_F(BmpmanRenderTargetTest, destroyed_target_is_kept_until_the_last_reference) {
	EXPECT_TRUE(bm_release_rendertarget(target));
	EXPECT_TRUE(bm_is_valid(target));
	EXPECT_EQ(0, freed);

	EXPECT_EQ(1, bm_release_ref(target));
	EXPECT_EQ(1, freed);
}

TEST_F(BmpmanRenderTargetTest, only_the_final_release_leaves_the_active_target) {
	ASSERT_TRUE(bm_set_render_target(target));
	bm_add_ref(target);

	bm_release_ref(target);
	EXPECT_EQ(target, gr_screen.rendering_to_texture);

	bm_release_ref(target);
	EXPECT_EQ(-1, gr_screen.rendering_to_texture);
}

} // namespace
