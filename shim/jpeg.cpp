// Minimal C ABI over libjpeg-turbo: one JPEG in memory to packed BGRx.
#include <cstddef>
#include <cstdio>

#include <jpeglib.h>
#include <jerror.h>

#include <csetjmp>
#include <new>

struct FbtJpeg {
    jpeg_decompress_struct c;
    jpeg_error_mgr err;
    jmp_buf fail;
    bool truncated;
};

static FbtJpeg* self(j_common_ptr c) { return static_cast<FbtJpeg*>(c->client_data); }
static void on_error(j_common_ptr c) { longjmp(self(c)->fail, 1); }
static void on_message(j_common_ptr c, int level) {
    // USB cameras often leave stray bytes behind, which is harmless. Missing data is not: the
    // rest of the picture would be grey.
    int m = c->err->msg_code;
    if (level < 0 && (m == JWRN_JPEG_EOF || m == JWRN_HIT_MARKER)) self(c)->truncated = true;
}

extern "C" {
FbtJpeg* fbt_jpeg_new() {
    auto* j = new (std::nothrow) FbtJpeg;
    if (!j) return nullptr;
    j->c.err = jpeg_std_error(&j->err);
    j->err.error_exit = on_error;
    j->err.emit_message = on_message;
    j->c.client_data = j;
    if (setjmp(j->fail)) {
        delete j;
        return nullptr;
    }
    jpeg_create_decompress(&j->c);
    return j;
}

void fbt_jpeg_free(FbtJpeg* j) {
    jpeg_destroy_decompress(&j->c);
    delete j;
}

// `out` holds w * h * 4 bytes. Returns 0 only if the whole w x h picture was decoded.
int fbt_jpeg_decode(FbtJpeg* j, const unsigned char* data, size_t len, unsigned char* out, int w, int h) {
    j->truncated = false;
    if (setjmp(j->fail)) {
        jpeg_abort_decompress(&j->c);
        return -1;
    }
    jpeg_mem_src(&j->c, data, len);
    if (jpeg_read_header(&j->c, TRUE) != JPEG_HEADER_OK) ERREXIT(&j->c, JERR_NO_IMAGE);
    if (static_cast<int>(j->c.image_width) != w || static_cast<int>(j->c.image_height) != h) {
        jpeg_abort_decompress(&j->c);
        return -2;
    }
    j->c.out_color_space = JCS_EXT_BGRX;
    // Same choices as GStreamer's jpegdec; the difference is far below the camera's noise.
    j->c.dct_method = JDCT_IFAST;
    j->c.do_fancy_upsampling = FALSE;
    jpeg_start_decompress(&j->c);
    while (j->c.output_scanline < j->c.output_height) {
        JSAMPROW rows[8];
        int n = 0;
        for (; n < 8 && j->c.output_scanline + n < j->c.output_height; ++n)
            rows[n] = out + (static_cast<size_t>(j->c.output_scanline) + n) * w * 4;
        jpeg_read_scanlines(&j->c, rows, n);
    }
    jpeg_finish_decompress(&j->c);
    return j->truncated ? -3 : 0;
}
}
