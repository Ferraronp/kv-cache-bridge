#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int kv_init();
const char * kv_error();
int kv_uuid(char * hex);
int kv_versions(int * driver, int * runtime);
int kv_alloc(size_t bytes, void ** ptr, void * handle64);
int kv_open(const void * handle64, void ** ptr);
int kv_close(void * ptr);
int kv_free(void * ptr);
int kv_begin(const char * name, void ** phase);
int kv_copy(void * phase, void * dst, const void * src, size_t bytes);
int kv_end(void * phase, float * gpu_ms);
int kv_download(void * host, const void * dev, size_t bytes);
int kv_fill(void * ptr, int value, size_t bytes);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
int kv_load_quant(const char * cubin);
int kv_quant(void * phase, void * dst, const void * src, size_t values, int type);
int kv_upload_probe(void * dst, const void * host, size_t bytes);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
int kv_export_range(const void * ptr, size_t bytes, void * handle64, size_t * offset, size_t * capacity);
int kv_convert_live(void * phase, void * dst, const void * src, size_t values, int src_type, int dst_type);
#ifdef __cplusplus
}
#endif
