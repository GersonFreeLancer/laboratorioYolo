package com.illareklab.yololab_22200024.detector

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

class ObjectDetectorHelper(
    private val context: Context,
    private val modelName: String = "yolov8n_person_fp16.tflite",
    private val inputSize: Int = 320,

    // 0.5f significa que la detección debe tener
    // al menos 50 % de confianza.
    private val confThreshold: Float = 0.5f,

    // Umbral utilizado por Non-Max Suppression.
    private val iouThreshold: Float = 0.45f
) {

    companion object {
        // Índice de la clase "person" dentro de COCO.
        private const val PERSON_CLASS_ID = 0

        private const val TAG = "ObjectDetectorHelper"
    }

    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    private lateinit var inputBuffer: ByteBuffer
    private lateinit var outputBuffer: FloatBuffer

    private var numBoxes: Int = 0

    init {
        setupInterpreter()
    }

    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelName)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel

        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    private fun setupInterpreter() {
        try {
            val options = Interpreter.Options()
            val compatibilityList = CompatibilityList()

            if (compatibilityList.isDelegateSupportedOnThisDevice) {
                gpuDelegate = GpuDelegate(
                    compatibilityList.bestOptionsForThisDevice
                )

                options.addDelegate(gpuDelegate)
            } else {
                options.setNumThreads(4)
            }

            interpreter = Interpreter(
                loadModelFile(),
                options
            )

            val outputTensor =
                interpreter?.getOutputTensor(0)

            val outputShape =
                outputTensor?.shape()
                    ?: intArrayOf(1, 84, 2100)

            numBoxes = outputShape[2]

            // Entrada NCHW:
            // 1 imagen × 3 canales × 320 × 320 × 4 bytes.
            inputBuffer = ByteBuffer.allocateDirect(
                1 * 3 * inputSize * inputSize * 4
            ).apply {
                order(ByteOrder.nativeOrder())
            }

            outputBuffer = FloatBuffer.allocate(
                outputShape[1] * outputShape[2]
            )

            Log.d(
                TAG,
                "Modelo iniciado: $modelName. " +
                        "Salida: ${outputShape.contentToString()}"
            )
        } catch (e: Exception) {
            Log.e(
                TAG,
                "Error al iniciar el modelo: ${e.message}",
                e
            )
        }
    }

    fun detect(
        originalBitmap: Bitmap
    ): List<BoundingBox> {
        val currentInterpreter =
            interpreter ?: return emptyList()

        return try {
            val resizedBitmap = ImageUtils.letterbox(
                originalBitmap,
                inputSize
            )

            inputBuffer.rewind()

            val pixels = IntArray(
                inputSize * inputSize
            )

            resizedBitmap.getPixels(
                pixels,
                0,
                inputSize,
                0,
                0,
                inputSize,
                inputSize
            )

            /*
             * El modelo recibe NCHW:
             *
             * primero todos los valores del canal rojo,
             * después todos los verdes
             * y finalmente todos los azules.
             */
            for (channel in 0 until 3) {
                for (index in 0 until inputSize * inputSize) {
                    val pixel = pixels[index]

                    val value = when (channel) {
                        0 -> {
                            ((pixel shr 16) and 0xFF) / 255f
                        }

                        1 -> {
                            ((pixel shr 8) and 0xFF) / 255f
                        }

                        2 -> {
                            (pixel and 0xFF) / 255f
                        }

                        else -> 0f
                    }

                    inputBuffer.putFloat(value)
                }
            }

            outputBuffer.rewind()

            currentInterpreter.run(
                inputBuffer,
                outputBuffer
            )

            decodeOutput(
                originalBitmap.width,
                originalBitmap.height
            )
        } catch (e: Exception) {
            Log.e(
                TAG,
                "Error durante la detección: ${e.message}",
                e
            )

            emptyList()
        }
    }

    private fun decodeOutput(
        originalWidth: Int,
        originalHeight: Int
    ): List<BoundingBox> {
        val results = mutableListOf<BoundingBox>()

        outputBuffer.rewind()

        val rawOutput = FloatArray(
            outputBuffer.capacity()
        )

        outputBuffer.get(rawOutput)

        /*
         * Se revierte el letterbox para obtener nuevamente
         * coordenadas correspondientes al frame original.
         */
        val scale = min(
            inputSize.toFloat() / originalWidth,
            inputSize.toFloat() / originalHeight
        )

        val paddingX =
            (inputSize - originalWidth * scale) / 2f

        val paddingY =
            (inputSize - originalHeight * scale) / 2f

        for (index in 0 until numBoxes) {
            /*
             * Las primeras cuatro filas son:
             * cx, cy, width y height.
             *
             * Los puntajes de las clases empiezan en la fila 4.
             * PERSON_CLASS_ID es 0.
             */
            val personScore = rawOutput[
                (PERSON_CLASS_ID + 4) * numBoxes + index
            ]

            if (personScore > confThreshold) {
                var centerX =
                    rawOutput[index]

                var centerY =
                    rawOutput[numBoxes + index]

                var boxWidth =
                    rawOutput[2 * numBoxes + index]

                var boxHeight =
                    rawOutput[3 * numBoxes + index]

                /*
                 * Algunos modelos entregan coordenadas entre
                 * 0 y 1. En ese caso se convierten a píxeles.
                 */
                if (
                    centerX <= 1f &&
                    centerY <= 1f &&
                    boxWidth <= 1f &&
                    boxHeight <= 1f
                ) {
                    centerX *= inputSize
                    centerY *= inputSize
                    boxWidth *= inputSize
                    boxHeight *= inputSize
                }

                val x1 =
                    (centerX - boxWidth / 2f - paddingX) / scale

                val y1 =
                    (centerY - boxHeight / 2f - paddingY) / scale

                val x2 =
                    (centerX + boxWidth / 2f - paddingX) / scale

                val y2 =
                    (centerY + boxHeight / 2f - paddingY) / scale

                results.add(
                    BoundingBox(
                        x1 = x1.coerceIn(
                            0f,
                            originalWidth.toFloat()
                        ),
                        y1 = y1.coerceIn(
                            0f,
                            originalHeight.toFloat()
                        ),
                        x2 = x2.coerceIn(
                            0f,
                            originalWidth.toFloat()
                        ),
                        y2 = y2.coerceIn(
                            0f,
                            originalHeight.toFloat()
                        ),
                        score = personScore,
                        classId = PERSON_CLASS_ID,
                        label = "person"
                    )
                )
            }
        }

        return nonMaxSuppression(results)
    }

    private fun nonMaxSuppression(
        boxes: List<BoundingBox>
    ): List<BoundingBox> {
        val sortedBoxes = boxes
            .sortedByDescending { it.score }
            .toMutableList()

        val selectedBoxes =
            mutableListOf<BoundingBox>()

        while (sortedBoxes.isNotEmpty()) {
            val bestBox = sortedBoxes.removeAt(0)

            selectedBoxes.add(bestBox)

            sortedBoxes.removeAll { candidate ->
                candidate.classId == bestBox.classId &&
                        intersectionOverUnion(
                            bestBox,
                            candidate
                        ) > iouThreshold
            }
        }

        return selectedBoxes
    }

    private fun intersectionOverUnion(
        first: BoundingBox,
        second: BoundingBox
    ): Float {
        val intersectionX1 =
            max(first.x1, second.x1)

        val intersectionY1 =
            max(first.y1, second.y1)

        val intersectionX2 =
            min(first.x2, second.x2)

        val intersectionY2 =
            min(first.y2, second.y2)

        val intersectionArea =
            max(0f, intersectionX2 - intersectionX1) *
                    max(0f, intersectionY2 - intersectionY1)

        val firstArea =
            (first.x2 - first.x1) *
                    (first.y2 - first.y1)

        val secondArea =
            (second.x2 - second.x1) *
                    (second.y2 - second.y1)

        val unionArea =
            firstArea + secondArea - intersectionArea

        return if (unionArea <= 0f) {
            0f
        } else {
            intersectionArea / unionArea
        }
    }

    fun close() {
        interpreter?.close()
        interpreter = null

        gpuDelegate?.close()
        gpuDelegate = null
    }
}