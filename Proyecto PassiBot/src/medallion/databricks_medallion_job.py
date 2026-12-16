"""Pipeline Medallion (Bronze -> Silver -> Gold) en PySpark y Delta Lake."""

from __future__ import annotations

import io
import re


def clean_pdf_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def run_databricks_medallion(
    spark,
    sources_volume_path: str = "/Volumes/workspace/default/passibot_sources",
    catalog_schema: str = "workspace.default",
) -> None:
    """Ejecuta las capas Bronze, Silver y Gold en tablas Delta de Databricks."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import ArrayType, IntegerType, StringType, StructField, StructType

    # 1. CAPA BRONZE: Ingesta binaria inmutable con sha2(content, 256)
    bronze_df = (
        spark.read.format("binaryFile")
        .option("pathGlobFilter", "*.pdf")
        .load(sources_volume_path)
        .withColumn("sha256", F.sha2(F.col("content"), 256))
        .withColumn("ingestion_time", F.current_timestamp())
        .dropDuplicates(["sha256"])
    )
    bronze_df.write.format("delta").mode("overwrite").saveAsTable(f"{catalog_schema}.passibot_bronze_docs")

    # 2. CAPA SILVER: Extracción PyMuPDF en Spark UDF y limpieza estructural
    page_schema = ArrayType(
        StructType(
            [
                StructField("page", IntegerType(), False),
                StructField("text", StringType(), False),
            ]
        )
    )

    @F.udf(returnType=page_schema)
    def extract_pages_udf(content_bytes: bytes):
        import fitz

        pages = []
        with fitz.open(stream=io.BytesIO(content_bytes), filetype="pdf") as doc:
            for idx, page in enumerate(doc, start=1):
                cleaned = clean_pdf_text(page.get_text("text", sort=True))
                if len(cleaned) >= 80:
                    pages.append({"page": idx, "text": cleaned})
        return pages

    silver_df = (
        spark.table(f"{catalog_schema}.passibot_bronze_docs")
        .withColumn("source", F.element_at(F.split(F.col("path"), "/"), -1))
        .withColumn("pages", extract_pages_udf(F.col("content")))
        .select("sha256", "source", F.explode("pages").alias("p"))
        .select(
            "sha256",
            "source",
            F.col("p.page").alias("page"),
            F.col("p.text").alias("text"),
        )
    )
    silver_df.write.format("delta").mode("overwrite").saveAsTable(f"{catalog_schema}.passibot_silver_pages")

    # 3. CAPA GOLD: Chunking document-aware (700 palabras, overlap 120)
    @F.udf(returnType=ArrayType(StringType()))
    def chunk_words_udf(text: str):
        words = text.split()
        if len(words) < 40:
            return []
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + 700, len(words))
            window = words[start:end]
            if len(window) >= 40:
                chunks.append(" ".join(window))
            if end == len(words):
                break
            start = max(end - 120, start + 1)
        return chunks

    gold_df = (
        spark.table(f"{catalog_schema}.passibot_silver_pages")
        .withColumn("chunk_text", F.explode(chunk_words_udf(F.col("text"))))
        .withColumn("chunk_id", F.monotonically_increasing_id())
        .select("chunk_id", "source", F.col("page").alias("page_start"), F.col("page").alias("page_end"), "chunk_text")
    )
    gold_df.write.format("delta").mode("overwrite").saveAsTable(f"{catalog_schema}.passibot_gold_chunks")
