package com.example.cocoonai

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

class MainActivity : AppCompatActivity() {
    private val labels = listOf("Crushed", "Flossy", "Good", "Malformed", "Pierced", "Stained")
    private val counts = IntArray(6)
    private var interpreter: Interpreter? = null
    private var selectedBitmap: Bitmap? = null
    private lateinit var status: TextView
    private lateinit var result: TextView
    private lateinit var countView: TextView
    private lateinit var preview: ImageView
    private lateinit var chart: ChartView
    private val prefs by lazy { getSharedPreferences("cocoon_daily", MODE_PRIVATE) }
    private val pickImage = registerForActivityResult(androidx.activity.result.contract.ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            contentResolver.openInputStream(uri)?.use { stream ->
                selectedBitmap = BitmapFactory.decodeStream(stream)
                preview.setImageBitmap(selectedBitmap)
                result.text = "Image selected. Tap Identify Cocoon."
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        loadToday()
        buildScreen()
        try {
            interpreter = Interpreter(loadModel())
            status.text = "AI model loaded • Ready"
        } catch (e: Exception) {
            status.text = "Model loading error: ${e.message}"
        }
        refresh()
    }

    private fun loadModel(): MappedByteBuffer {
        val fd = assets.openFd("cocoon_model.tflite")
        FileInputStream(fd.fileDescriptor).channel.use { channel ->
            return channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

    private fun buildScreen() {
        val scroll = ScrollView(this)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 32)
            setBackgroundColor(Color.rgb(246, 249, 247))
        }
        scroll.addView(layout)
        setContentView(scroll)

        fun text(s: String, size: Float, bold: Boolean = false): TextView =
            TextView(this).apply { text = s; textSize = size; setTextColor(Color.rgb(27, 55, 43)); if (bold) setTypeface(null, 1); setPadding(0, 8, 0, 8) }
        fun button(s: String, action: () -> Unit): Button =
            Button(this).apply { text = s; setOnClickListener { action() } }

        layout.addView(text("Cocoon AI", 28f, true))
        layout.addView(text("Silkworm cocoon identification & daily counting", 14f))
        status = text("Loading AI model…", 13f)
        layout.addView(status)
        preview = ImageView(this).apply {
            layoutParams = LinearLayout.LayoutParams(-1, 220).apply { topMargin = 12; bottomMargin = 8 }
            scaleType = ImageView.ScaleType.CENTER_CROP
            setBackgroundColor(Color.LTGRAY)
        }
        layout.addView(preview)
        layout.addView(button("Choose Cocoon Photo") { pickImage.launch("image/*") })
        layout.addView(button("Identify Cocoon") { identify() })
        result = text("Choose a photo to begin.", 18f, true)
        layout.addView(result)
        layout.addView(text("Daily count • ${today()}", 20f, true))
        countView = text("", 16f)
        layout.addView(countView)
        labels.forEachIndexed { i, label ->
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
            row.addView(TextView(this).apply { text = label; textSize = 16f; setTextColor(Color.DKGRAY) }, LinearLayout.LayoutParams(0, -2, 1f))
            row.addView(button("−") { counts[i] = max(0, counts[i] - 1); saveToday(); refresh() })
            row.addView(button("+") { counts[i]++; saveToday(); refresh() })
            layout.addView(row)
        }
        layout.addView(button("Reset today's count") {
            counts.fill(0); saveToday(); refresh()
        })
        layout.addView(text("Daily distribution • Pie chart", 20f, true))
        chart = ChartView(this)
        layout.addView(chart, LinearLayout.LayoutParams(-1, 230))
        layout.addView(text("Daily counts by type • Bar chart", 20f, true))
        val bars = ChartView(this).apply { showBars = true }
        layout.addView(bars, LinearLayout.LayoutParams(-1, 230))
        layout.addView(text("Counts are stored on this device for the current date. AI prediction should be checked by the user before saving.", 12f))
        this.chart = chart
    }

    private fun identify() {
        val bitmap = selectedBitmap ?: run { result.text = "Please choose a photo first."; return }
        val tflite = interpreter ?: run { result.text = "AI model is not available."; return }
        try {
            val inputTensor = tflite.getInputTensor(0)
            val shape = inputTensor.shape()
            if (shape.size < 4) { result.text = "Unsupported model input shape."; return }
            val height = shape[1]; val width = shape[2]; val channels = shape[3]
            val resized = Bitmap.createScaledBitmap(bitmap, width, height, true)
            val input = ByteBuffer.allocateDirect(inputTensor.numBytes()).order(ByteOrder.nativeOrder())
            val type = inputTensor.dataType().toString()
            val pixels = IntArray(width * height)
            resized.getPixels(pixels, 0, width, 0, 0, width, height)
            val quant = inputTensor.quantizationParams()
            for (p in pixels) {
                val rgb = intArrayOf(Color.red(p), Color.green(p), Color.blue(p))
                for (c in 0 until channels) {
                    val v = if (c < 3) rgb[c] else 0
                    if (type.contains("FLOAT32")) input.putFloat(v / 255.0f)
                    else {
                        val scale = if (quant.scale > 0) quant.scale else 1.0f
                        val q = (v / 255.0f / scale + quant.zeroPoint).toInt().coerceIn(-128, 127)
                        input.put(q.toByte())
                    }
                }
            }
            input.rewind()
            val outTensor = tflite.getOutputTensor(0)
            val outShape = outTensor.shape()
            val outputSize = outShape.fold(1) { a, b -> a * b }
            val output = Array(1) { FloatArray(outputSize) }
            tflite.run(input, output)
            val values = output[0]
            val best = values.indices.maxByOrNull { values[it] } ?: 0
            val confidence = values[best].let { if (it in 0f..1f) it * 100 else it }
            val label = labels.getOrNull(best) ?: "Unknown"
            result.text = "Prediction: $label\nConfidence: ${"%.1f".format(Locale.US, confidence)}%\nCheck the result, then add it to today's count."
            if (best in counts.indices) {
                val save = buttonDialog(label) { counts[best]++; saveToday(); refresh() }
                save
            }
        } catch (e: Exception) {
            result.text = "Identification failed: ${e.message}"
        }
    }

    private fun buttonDialog(label: String, onSave: () -> Unit) {
        android.app.AlertDialog.Builder(this)
            .setTitle("Save prediction?")
            .setMessage("Add one $label cocoon to today's count?")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Add to count") { _, _ -> onSave() }
            .show()
    }

    private fun today() = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())
    private fun loadToday() {
        val savedDate = prefs.getString("date", "")
        if (savedDate == today()) labels.indices.forEach { counts[it] = prefs.getInt(labels[it], 0) }
        else counts.fill(0)
    }
    private fun saveToday() {
        prefs.edit().putString("date", today()).apply { labels.indices.forEach { putInt(labels[it], counts[it]) } }.apply()
    }
    private fun refresh() {
        if (!::countView.isInitialized) return
        val total = counts.sum()
        countView.text = labels.indices.joinToString("\n") { "${labels[it]}: ${counts[it]}" } + "\n\nTOTAL: $total"
        chart.invalidate()
    }

    inner class ChartView(context: android.content.Context) : View(context) {
        var showBars = false
        private val paint = android.graphics.Paint(3)
        private val colors = intArrayOf(Color.rgb(206,80,74), Color.rgb(221,157,57), Color.rgb(52,139,94), Color.rgb(132,100,170), Color.rgb(65,130,190), Color.rgb(155,155,155))
        override fun onDraw(canvas: android.graphics.Canvas) {
            super.onDraw(canvas)
            val total = counts.sum().coerceAtLeast(1)
            if (showBars) {
                val maxV = counts.maxOrNull()?.coerceAtLeast(1) ?: 1
                val gap = width.toFloat() / 12
                val barW = gap
                counts.indices.forEach { i ->
                    val h = (height - 55f) * counts[i] / maxV
                    paint.color = colors[i]
                    canvas.drawRect(gap + i * (barW + gap * .8f), height - 35f - h, gap + i * (barW + gap * .8f) + barW, height - 35f, paint)
                    paint.color = Color.DKGRAY; paint.textSize = 19f
                    canvas.drawText(counts[i].toString(), gap + i * (barW + gap * .8f), height - 40f - h, paint)
                    paint.textSize = 12f
                    canvas.drawText(labels[i].take(3), gap + i * (barW + gap * .8f), height - 12f, paint)
                }
            } else {
                var start = -90f
                val cx = width / 2f; val cy = height / 2f; val radius = min(width, height) * .34f
                counts.indices.forEach { i ->
                    val sweep = 360f * counts[i] / total
                    paint.color = colors[i]
                    canvas.drawArc(cx-radius, cy-radius, cx+radius, cy+radius, start, sweep, true, paint)
                    start += sweep
                }
                paint.color = Color.WHITE
                canvas.drawCircle(cx, cy, radius * .52f, paint)
                paint.color = Color.DKGRAY; paint.textAlign = android.graphics.Paint.Align.CENTER; paint.textSize = 24f
                canvas.drawText(counts.sum().toString(), cx, cy + 8f, paint)
            }
        }
    }

    override fun onDestroy() { interpreter?.close(); super.onDestroy() }
}
