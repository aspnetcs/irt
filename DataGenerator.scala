import org.apache.spark.sql.{SparkSession, DataFrame}
import org.apache.spark.sql.functions._
import scala.util.Random

/**
 * 生成用于IRT模型的真实数据集
 */
object DataGenerator {
  
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("IRTDataGenerator")
      .master("local[*]")
      .getOrCreate()
    
    import spark.implicits._
    
    // 生成考试响应数据
    val examData = generateExamData(spark, numStudents = 5000, numQuestions = 40)
    examData.coalesce(1)
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv("data/exam_responses")
    
    println("考试数据已生成: data/exam_responses")
    
    // 生成问卷调查数据
    val surveyData = generateSurveyData(spark, numRespondents = 3000, numQuestions = 20)
    surveyData.coalesce(1)
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv("data/survey_responses")
    
    println("问卷调查数据已生成: data/survey_responses")
    
    spark.stop()
  }
  
  /**
   * 生成考试响应数据（二分评分）
   */
  def generateExamData(spark: SparkSession, 
                       numStudents: Int,
                       numQuestions: Int): DataFrame = {
    import spark.implicits._
    
    val random = new Random(123)
    
    // 生成真实参数
    val studentAbility = Array.fill(numStudents)(random.nextGaussian())
    val questionDifficulty = Array.fill(numQuestions)(random.nextGaussian())
    val questionDiscrimination = Array.fill(numQuestions)(0.5 + random.nextDouble() * 1.5)
    
    // 生成响应
    val data = for {
      studentId <- 1 to numStudents
      questionId <- 1 to numQuestions
      theta = studentAbility(studentId - 1)
      b = questionDifficulty(questionId - 1)
      a = questionDiscrimination(questionId - 1)
      prob = 1.0 / (1.0 + math.exp(-1.7 * a * (theta - b)))
      response = if (random.nextDouble() < prob) 1 else 0
    } yield (studentId, questionId, response, theta, b, a)
    
    data.toDF("student_id", "question_id", "response", 
              "true_ability", "true_difficulty", "true_discrimination")
  }
  
  /**
   * 生成问卷调查数据（多级评分，转换为二分）
   */
  def generateSurveyData(spark: SparkSession,
                         numRespondents: Int,
                         numQuestions: Int): DataFrame = {
    import spark.implicits._
    
    val random = new Random(456)
    
    val data = for {
      respondentId <- 1 to numRespondents
      questionId <- 1 to numQuestions
      traitLevel = random.nextGaussian() * 1.5
      threshold = random.nextGaussian()
      // 将多级评分转换为二分响应
      response = if (traitLevel > threshold) 1 else 0
    } yield (respondentId, questionId, response, traitLevel, threshold)
    
    data.toDF("respondent_id", "question_id", "response",
              "trait_level", "threshold")
  }
}