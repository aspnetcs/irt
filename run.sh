#!/bin/bash

# 编译项目
echo "编译项目..."
sbt clean compile assembly

# 生成数据
echo "生成测试数据..."
spark-submit \
  --class DataGenerator \
  --master local[*] \
  target/scala-2.12/irt-model-spark-assembly-1.0.jar

# 运行IRT模型
echo "运行IRT模型..."
spark-submit \
  --class IRTModel \
  --master local[*] \
  --executor-memory 4g \
  --driver-memory 2g \
  target/scala-2.12/irt-model-spark-assembly-1.0.jar

echo "程序运行完成！"