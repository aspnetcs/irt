import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.Row
import org.apache.spark.rdd.RDD
import scala.math.{exp, log, sqrt}
import scala.util.Random

/**
 * IRT 2PL 模型 (双参数逻辑斯蒂模型)
 * P(θ) = 1 / (1 + exp(-a*(θ-b)))
 * 其中:
 * a - 区分度参数
 * b - 难度参数
 * θ - 能力参数
 */
class IRTModel extends Serializable {
  // 模型参数
  var discrimination: Array[Double] = _ // 区分度参数 a
  var difficulty: Array[Double] = _     // 难度参数 b
  var theta: Array[Double] = _          // 能力参数 θ

  /**
   * 使用EM 算法训练IRT 模型
   * @param data RDD[(用户ID, 项目ID, 响应)]
   * @param numItems 项目数量
   * @param numQuadPoints 高斯求积节点数
   * @param maxIter 最大迭代次数
   */
  def fit(data: RDD[(Int, Int, Int)],
          numItems: Int,
          numQuadPoints: Int = 21,
          maxIter: Int = 100,
          tol: Double = 1e-4): Unit = {
    val sc = data.sparkContext
    // 初始化参数
    discrimination = Array.fill(numItems)(1.0)
    difficulty = Array.fill(numItems)(0.0)
    // 高斯-埃尔米特求积节点和权重
    val (quadPoints, quadWeights) = gaussHermiteQuadrature(numQuadPoints)
    var iter = 0
    var delta = Double.MaxValue
    while (iter < maxIter && delta > tol) {
      // E 步:计算后验概率
      val posteriorData = computePosterior(data, quadPoints, quadWeights, numItems)
      // M 步:更新项目参数
      val newParams = maximizeParameters(posteriorData, quadPoints, quadWeights, numItems)
      // 计算参数变化
      val newDiscrimination = newParams._1
      val newDifficulty = newParams._2
      delta = computeParameterChange(newDiscrimination, newDifficulty)
      // 更新参数
      discrimination = newDiscrimination
      difficulty = newDifficulty
      iter += 1
      if (iter % 10 == 0) {
        println(s"Iteration$iter: delta =$delta")
      }
    }
    println(s"Training completed after$iter iterations")
  }

  /**
   * E 步:计算后验概率
   */
  private def computePosterior(data: RDD[(Int, Int, Int)],
                               quadPoints: Array[Double],
                               quadWeights: Array[Double],
                               numItems: Int): RDD[(Int, Array[Double], Array[Array[Double]])] = {
    val bcDiscrimination = data.sparkContext.broadcast(discrimination)
    val bcDifficulty = data.sparkContext.broadcast(difficulty)
    // 按用户分组计算似然
    val userPosterior = data.groupBy(_._1).map { case (userId, responses) =>
      val responseList = responses.toSeq
      // 计算每个求积节点的似然
      val likelihoods = quadPoints.map { theta =>
        var logLik = 0.0
        responseList.foreach { case (_, itemId, response) =>
          val a = bcDiscrimination.value(itemId - 1)
          val b = bcDifficulty.value(itemId - 1)
          val p = 1.0 / (1.0 + exp(-a * (theta - b)))
          if (response == 1) {
            logLik += log(p)
          } else {
            logLik += log(1.0 - p)
          }
        }
        exp(logLik)
      }
      // 计算后验概率
      val priorLikelihood = likelihoods.zip(quadWeights).map { case (lik, w) => lik * w }
      val sumPriorLikelihood = priorLikelihood.sum
      val posterior = priorLikelihood.map(_ / sumPriorLikelihood)
      // 为每个项目计算期望
      val expectedCorrect = Array.ofDim[Double](numItems)
      val expectedSquare = Array.ofDim[Array[Double]](numItems)
      for (i <- 0 until numItems) {
        expectedSquare(i) = Array.ofDim[Double](2) // [E(X), E(X^2)]
      }
      // 计算每个项目的期望
      quadPoints.indices.foreach { qIdx =>
        val theta = quadPoints(qIdx)
        val weight = posterior(qIdx)
        responseList.foreach { case (_, itemId, response) =>
          val a = bcDiscrimination.value(itemId - 1)
          val b = bcDifficulty.value(itemId - 1)
          val p = 1.0 / (1.0 + exp(-a * (theta - b)))
          expectedCorrect(itemId - 1) += weight
          expectedSquare(itemId - 1)(0) += weight * p
          expectedSquare(itemId - 1)(1) += weight * (1.0 - p)
        }
      }
      (userId, expectedCorrect, expectedSquare)
    }
    userPosterior
  }

  /**
   * M 步:最大化项目参数
   */
  private def maximizeParameters(posteriorData: RDD[(Int, Array[Double], Array[Array[Double]])],
                                 quadPoints: Array[Double],
                                 quadWeights: Array[Double],
                                 numItems: Int): (Array[Double], Array[Double]) = {
    // 收集所有项目的期望
    val itemExpectations = Array.ofDim[Array[Double]](numItems)
    val itemCounts = Array.ofDim[Int](numItems)
    for (i <- 0 until numItems) {
      // 修复：将sum_theta^2改为sum_theta²，避免语法错误
      itemExpectations(i) = Array.fill(4)(0.0) // [sum_y, sum_y*theta, sum_theta, sum_theta²]
    }

    posteriorData.collect().foreach { case (_, expectedCorrect, expectedSquare) =>
      for (i <- 0 until numItems) {
        itemExpectations(i)(0) += expectedCorrect(i) // sum_y
        itemExpectations(i)(1) += expectedSquare(i)(0) // sum_y*theta
        itemCounts(i) += 1
      }
    }

    // 估计参数
    val newDiscrimination = Array.ofDim[Double](numItems)
    val newDifficulty = Array.ofDim[Double](numItems)
    for (i <- 0 until numItems) {
      if (itemCounts(i) > 0) {
        val p = itemExpectations(i)(0) / itemCounts(i)
        // 简化的参数估计
        newDiscrimination(i) = discrimination(i)
        newDifficulty(i) = -log(1.0/p - 1.0) / discrimination(i)
        // 参数约束
        newDiscrimination(i) = math.max(0.1, math.min(3.0, newDiscrimination(i)))
        newDifficulty(i) = math.max(-3.0, math.min(3.0, newDifficulty(i)))
      } else {
        newDiscrimination(i) = discrimination(i)
        newDifficulty(i) = difficulty(i)
      }
    }
    (newDiscrimination, newDifficulty)
  }

  /**
   * 计算参数变化
   */
  private def computeParameterChange(newDiscrimination: Array[Double],
                                     newDifficulty: Array[Double]): Double = {
    val aChange = discrimination.zip(newDiscrimination).map { case (old, new_) =>
      math.abs(old - new_)
    }.sum / discrimination.length
    val bChange = difficulty.zip(newDifficulty).map { case (old, new_) =>
      math.abs(old - new_)
    }.sum / difficulty.length
    aChange + bChange
  }

  /**
   * 高斯-埃尔米特求积
   */
  private def gaussHermiteQuadrature(n: Int): (Array[Double], Array[Double]) = {
    // 简化的求积节点和权重
    val points = Array.tabulate(n)(i => -3.0 + 6.0 * i / (n - 1))
    val weights = Array.fill(n)(1.0 / n)
    (points, weights)
  }

  /**
   * 预测响应概率
   */
  def predict(userTheta: Double, itemId: Int): Double = {
    require(itemId > 0 && itemId <= discrimination.length, "无效的项目ID")
    val a = discrimination(itemId - 1)
    val b = difficulty(itemId - 1)
    1.0 / (1.0 + exp(-a * (userTheta - b)))
  }

  /**
   * 估计用户能力
   */
  def estimateTheta(responses: Seq[(Int, Int)],
                    maxIter: Int = 50,
                    tol: Double = 1e-4): Double = {
    var theta = 0.0
    var iter = 0
    var delta = Double.MaxValue
    while (iter < maxIter && delta > tol) {
      var firstDeriv = 0.0
      var secondDeriv = 0.0
      responses.foreach { case (itemId, response) =>
        val a = discrimination(itemId - 1)
        val b = difficulty(itemId - 1)
        val p = 1.0 / (1.0 + exp(-a * (theta - b)))
        firstDeriv += a * (response - p)
        secondDeriv -= a * a * p * (1.0 - p)
      }
      val newTheta = theta - firstDeriv / secondDeriv
      delta = math.abs(newTheta - theta)
      theta = newTheta
      iter += 1
    }
    theta
  }
}

/**
 * IRT 模型训练器
 */
object IRTModel {
  def main(args: Array[String]): Unit = {
    // 创建SparkSession（无硬编码master地址）
    val spark = SparkSession.builder()
      .appName("IRTModel")
      .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .getOrCreate()
    import spark.implicits._

    println("开始IRT 模型训练...")
    // 生成模拟数据
    val (trainingData, testData, numItems, numUsers) = generateSimulatedData(spark)
    println(s"生成数据:$numUsers 用户,$numItems 项目")
    println(s"训练数据:${trainingData.count()} 条记录")
    println(s"测试数据:${testData.count()} 条记录")

    // 创建IRT 模型
    val irtModel = new IRTModel()
    // 训练模型（明确row为Row类型）
    val startTime = System.currentTimeMillis()
    irtModel.fit(
      trainingData.rdd.map { row: Row => (row.getInt(0), row.getInt(1), row.getInt(2)) },
      numItems,
      numQuadPoints = 21,
      maxIter = 50
    )
    val endTime = System.currentTimeMillis()
    println(s"模型训练完成, 耗时:${(endTime - startTime) / 1000.0} 秒")

    // 输出模型参数
    println("\n项目参数估计:")
    println("项目ID\t区分度(a)\t难度(b)")
    for (i <- 0 until math.min(10, numItems)) {
      println(f"${i+1}%d\t${irtModel.discrimination(i)}%.4f\t${irtModel.difficulty(i)}%.4f")
    }

    // 在测试集上评估
    val testResults = evaluateModel(irtModel, testData, spark)
    println(s"\n测试集RMSE:${testResults._1}")
    println(s"测试集准确率:${testResults._2}")

    // 能力估计示例 (前5 个用户)
    println("\n能力估计示例 (前5 个用户):")
    val userResponses = testData.rdd
      .map { row: Row => (row.getInt(0), (row.getInt(1), row.getInt(2))) }
      .groupByKey()
      .mapValues(_.toSeq)
      .take(5)
    userResponses.foreach { case (userId, responses) =>
      val theta = irtModel.estimateTheta(responses)
      println(f"用户$userId%d: θ =$theta%.4f")
    }

    spark.stop()
  }

  /**
   * 生成模拟数据（返回明确Dataset[Row]类型）
   */
  def generateSimulatedData(spark: SparkSession,
                            numUsers: Int = 1000,
                            numItems: Int = 50,
                            responsesPerUser: Int = 20):
  (org.apache.spark.sql.Dataset[Row], org.apache.spark.sql.Dataset[Row], Int, Int) = {
    import spark.implicits._
    val random = new Random(42)
    // 生成真实参数
    val trueDiscrimination = Array.fill(numItems)(0.5 + random.nextDouble() * 2.0) // a ~ [0.5, 2.5]
    val trueDifficulty = Array.fill(numItems)(-2.0 + random.nextDouble() * 4.0)   // b ~ [-2, 2]
    val trueTheta = Array.fill(numUsers)(-2.0 + random.nextDouble() * 4.0)       // θ ~ [-2, 2]

    // 生成响应数据
    val data = for {
      userId <- 1 to numUsers
      _ <- 1 to responsesPerUser
      itemId = random.nextInt(numItems) + 1
      theta = trueTheta(userId - 1)
      a = trueDiscrimination(itemId - 1)
      b = trueDifficulty(itemId - 1)
      prob = 1.0 / (1.0 + math.exp(-a * (theta - b)))
      response = if (random.nextDouble() < prob) 1 else 0
    } yield (userId, itemId, response)

    // 划分训练集和测试集 (80%训练, 20%测试)
    val splitData = data.zipWithIndex.map { case (row, idx) =>
      (row._1, row._2, row._3, if (random.nextDouble() < 0.8) "train" else "test")
    }
    val trainingData = splitData.filter(_._4 == "train")
      .map { case (u, i, r, _) => (u, i, r) }
      .toDF("userId", "itemId", "response")
    val testData = splitData.filter(_._4 == "test")
      .map { case (u, i, r, _) => (u, i, r) }
      .toDF("userId", "itemId", "response")

    (trainingData, testData, numItems, numUsers)
  }

  /**
   * 评估模型性能（修复版：直接从RDD处理，避开Row序列化问题）
   */
  def evaluateModel(model: IRTModel,
                    testData: org.apache.spark.sql.Dataset[Row],
                    spark: SparkSession): (Double, Double) = {
    import spark.implicits._
    // 直接从 RDD 处理，避免 Dataset[Row] 序列化问题
    val predictions = testData.rdd.map { row: Row =>
      val itemId = row.getInt(1)
      val response = row.getInt(2)
      // 估计用户能力
      val theta = model.estimateTheta(Seq((itemId, response)))
      val predictedProb = model.predict(theta, itemId)
      val predictedResponse = if (predictedProb > 0.5) 1 else 0
      (response, predictedProb, predictedResponse)
    }.collect()

    val rmse = math.sqrt(predictions.map { case (actual, prob, _) =>
      math.pow(actual - prob, 2)
    }.sum / predictions.length)
    val accuracy = predictions.count { case (actual, _, pred) =>
      actual == pred
    }.toDouble / predictions.length

    (rmse, accuracy)
  }
}
