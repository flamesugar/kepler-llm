// agent_docs_internal.h — shared Markdown-lite block model for the native
// document writers (agent_docs.c: HTML/DOCX/XLSX, agent_pdf.c: PDF).
#ifndef KLLM_AGENT_DOCS_INTERNAL_H
#define KLLM_AGENT_DOCS_INTERNAL_H
#include "kl_util.h"
#include <stddef.h>

enum { BLK_PARA, BLK_HEAD, BLK_BULLET, BLK_NUM, BLK_RULE };

typedef struct {
    int kind;
    int level;
    char *text;
} DocBlk;

typedef struct {
    DocBlk *v;
    int n, cap;
    KlBuf para;
} DocBlocks;

int agent_doc_parse_blocks(const char *content, DocBlocks *bs);
void agent_doc_blocks_free(DocBlocks *bs);

// agent_pdf.c — render parsed blocks to a PDF with an embedded TrueType font.
int agent_pdf_build(const char *title, const DocBlocks *bs, KlBuf *out,
                    char **err);

#endif
