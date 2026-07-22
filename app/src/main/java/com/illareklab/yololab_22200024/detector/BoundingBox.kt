package com.illareklab.yololab_22200024.detector

/**
 * Representa una detección realizada por el modelo YOLO.
 *
 * Las coordenadas corresponden al frame original de la cámara.
 */
data class BoundingBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val classId: Int,
    val label: String
)