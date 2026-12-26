plugins {
    id("net.fabricmc.fabric-loom-remap") version "1.14.9"
    id("maven-publish")
}

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(21))
    }
    withSourcesJar()
}

repositories {
    mavenCentral()
}

loom {
    accessWidenerPath.set(file("src/main/resources/envmod.accesswidener"))
}

dependencies {
    minecraft("com.mojang:minecraft:${project.property("minecraft_version")}")
    mappings("net.fabricmc:yarn:${project.property("yarn_mappings")}:v2")
    modImplementation("net.fabricmc:fabric-loader:${project.property("loader_version")}")

    // ONNX Runtime CPU inference (no Fabric API by design).
    implementation("com.microsoft.onnxruntime:onnxruntime:${project.property("onnxruntime_version")}")

    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<JavaCompile>().configureEach {
    options.encoding = "UTF-8"
    options.release.set(21)
}

tasks.test {
    useJUnitPlatform()
}

tasks.processResources {
    val modVersion = providers.gradleProperty("mod_version").getOrElse("0.0.0")
    inputs.property("version", modVersion)
    filesMatching("fabric.mod.json") {
        expand(mapOf("version" to modVersion))
    }
}

tasks.jar {
    from(sourceSets.main.get().output)
}
