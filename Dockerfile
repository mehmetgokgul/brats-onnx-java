FROM eclipse-temurin:25-jdk AS build
WORKDIR /build
COPY .mvn .mvn
COPY mvnw pom.xml ./
COPY src src
# Tests run in CI; they need the reference tensors, which are not copied here.
# The cache mount keeps ~/.m2 between builds without adding it to a layer.
RUN --mount=type=cache,target=/root/.m2 ./mvnw -B --no-transfer-progress package -DskipTests

# Not Alpine: ONNX Runtime's Linux library needs glibc.
FROM eclipse-temurin:25-jre
WORKDIR /app
COPY --from=build /build/target/*.jar app.jar
COPY export/unet.onnx export/unet.onnx
# Overrides 127.0.0.1 from application.properties, which is unreachable from outside the container.
# Publish the port on localhost only: -p 127.0.0.1:8080:8080
ENV SERVER_ADDRESS=0.0.0.0
# Without this ONNX Runtime sends usage telemetry to Microsoft over HTTPS (on by default).
ENV ORT_DISABLE_TELEMETRY=1
EXPOSE 8080
# Any unprivileged id; it cannot write to /app.
USER 10001
ENTRYPOINT ["java", "--enable-native-access=ALL-UNNAMED", "-jar", "app.jar"]
