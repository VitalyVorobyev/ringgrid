/*
 * smoke.c — minimal C consumer of the ringgrid C ABI.
 *
 * Verifies the ABI version, queries the version string, builds a detector from
 * the default target, runs detection on an in-memory blank image, reads an
 * error message, and frees everything. No PNG decoder needed — the image is
 * synthesized in memory.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ringgrid.h"

enum { WIDTH = 64, HEIGHT = 48 };

static int report(const char *what) {
    fprintf(stderr, "%s: %s\n", what, ringgrid_last_error_message());
    return 0;
}

/* Detection with the default fixed scale. */
static int detect(const RinggridDetector *det, const RinggridImage *image) {
    char *result = NULL;
    if (ringgrid_detect(det, image, &result) != RINGGRID_STATUS_OK) {
        return report("detect");
    }
    int ok = strstr(result, "detected_markers") != NULL;
    printf("detect: %zu bytes, detected_markers present: %s\n", strlen(result), ok ? "yes" : "no");
    ringgrid_string_free(result);
    return ok;
}

/* The scale strategy is config: switch to adaptive, then detect with
 * diagnostics (no lens model). */
static int detect_adaptive(RinggridDetector *det, const RinggridImage *image) {
    char *result = NULL;
    if (ringgrid_detector_update_config(det, "{\"scale\": {\"mode\": \"adaptive\"}}") !=
            RINGGRID_STATUS_OK ||
        ringgrid_detect_with_diagnostics(det, image, NULL, &result) != RINGGRID_STATUS_OK) {
        return report("adaptive detect_with_diagnostics");
    }
    int ok = strstr(result, "\"diagnostics\"") != NULL;
    printf("adaptive detect_with_diagnostics: %zu bytes\n", strlen(result));
    ringgrid_string_free(result);
    return ok;
}

/* A failure returns a status and leaves a message. */
static int reject_unknown_key(RinggridDetector *det) {
    RinggridStatus st = ringgrid_detector_update_config(det, "{\"scael\": null}");
    printf("expected error: %s: %s\n", ringgrid_status_str(st), ringgrid_last_error_message());
    return st == RINGGRID_STATUS_ERR_BAD_JSON &&
           strstr(ringgrid_last_error_message(), "scael") != NULL;
}

int main(void) {
    if (ringgrid_abi_version() != RINGGRID_ABI_VERSION) {
        fprintf(stderr, "ABI version mismatch\n");
        return 1;
    }

    char *version = NULL;
    if (ringgrid_version(&version) != RINGGRID_STATUS_OK) {
        return 1;
    }
    printf("ringgrid %s\n", version);
    ringgrid_string_free(version);

    char *target = NULL;
    RinggridDetector *det = NULL;
    if (ringgrid_default_target_json(&target) != RINGGRID_STATUS_OK) {
        report("target");
        return 1;
    }
    RinggridStatus st = ringgrid_detector_new(target, &det);
    ringgrid_string_free(target);
    if (st != RINGGRID_STATUS_OK) {
        report("detector_new");
        return 1;
    }

    static const uint8_t pixels[WIDTH * HEIGHT] = {0};
    const RinggridImage image = {
        .data = pixels,
        .width = WIDTH,
        .height = HEIGHT,
        .format = RINGGRID_PIXEL_FORMAT_GRAY,
    };
    int ok = detect(det, &image) && detect_adaptive(det, &image) && reject_unknown_key(det);
    ringgrid_detector_free(det);
    return ok ? 0 : 1;
}
